"""Operator registry used by the DuckDB transpiler."""

import contextlib
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Dict, Optional, Set, Tuple, Type

import duckdb
from duckdb.sqltypes import BOOLEAN, VARCHAR

import vtlengine.AST.Grammar.tokens as tokens
from vtlengine.DataTypes import (
    SCALAR_TYPES,
    SCALAR_TYPES_CLASS_REVERSE,
    Duration,
    Integer,
    Number,
    ScalarType,
    String,
    TimeInterval,
    TimePeriod,
)
from vtlengine.DataTypes.CastMasks import cast_with_mask
from vtlengine.Exceptions import RunTimeError
from vtlengine.Utils._number_config import (
    get_effective_comparison_digits,
    get_effective_numeric_digits,
)

# Ordering-only comparisons (TimeInterval ordering is forbidden).
_ORDERING_OPS: Set[str] = {tokens.GT, tokens.GTE, tokens.LT, tokens.LTE}

# Comparisons collapse a mono-measure dataset operand to a single ``bool_var``
# measure, the same way IN / NOT_IN / ISNULL do.
COMPARISON_OPS: Set[str] = _ORDERING_OPS | {tokens.EQ, tokens.NEQ}

# String operators needing VARCHAR input.
_STRING_UNARY_OPS: Set[str] = {
    tokens.UCASE,
    tokens.LCASE,
    tokens.LEN,
    tokens.TRIM,
    tokens.LTRIM,
    tokens.RTRIM,
}

_STRING_PARAM_OPS: Set[str] = {tokens.SUBSTR, tokens.REPLACE, tokens.INSTR}

# Operators whose scalar/component result is always Boolean (used to apply the
# boolean→string coercion, issues #923 and #1314).
_BOOLEAN_RESULT_BINOPS: Set[str] = {
    tokens.EQ,
    tokens.NEQ,
    tokens.GT,
    tokens.GTE,
    tokens.LT,
    tokens.LTE,
    tokens.AND,
    tokens.OR,
    tokens.XOR,
    tokens.IN,
    tokens.NOT_IN,
    tokens.CHARSET_MATCH,
}

_BOOLEAN_RESULT_UNARY_OPS: Set[str] = {tokens.NOT, tokens.ISNULL}

# Binary operators whose result type follows the VTL numeric promotion rules
# — Number if any operand is Number, Integer if all are Integer — except
# division, which always yields Number. Used to detect Number operands in
# cast-to-string (issue #1031). nvl belongs here because its result type is
# the promotion of its two operands; on non-numeric operands the promotion
# resolves to no type and the caller falls back to the default rendering.
_NUMERIC_RESULT_BINOPS: Set[str] = {
    tokens.PLUS,
    tokens.MINUS,
    tokens.MULT,
    tokens.DIV,
    tokens.MOD,
    tokens.NVL,
}

# Type mappings
VTL_TO_DUCKDB_TYPES: Dict[str, str] = {
    "Integer": "BIGINT",
    "Number": "DOUBLE",
    "String": "VARCHAR",
    "Boolean": "BOOLEAN",
    "Date": "TIMESTAMP",
    "TimePeriod": "VARCHAR",
    "TimeInterval": "VARCHAR",
    "Duration": "VARCHAR",
    "Null": "VARCHAR",
}


def get_duckdb_type(vtl_type: str) -> str:
    """Map a VTL type name to a DuckDB SQL type."""
    return VTL_TO_DUCKDB_TYPES.get(vtl_type, "VARCHAR")


@dataclass
class SQLOperator:
    """Definition of a SQL operator mapping."""

    sql_template: str
    is_prefix: bool = False
    dataset_handler: Optional[Callable[..., Any]] = None
    requires_context: bool = False
    custom_generator: Optional[Callable[..., str]] = None

    def sql(self, *operands: str) -> str:
        if self.custom_generator:
            return self.custom_generator(*operands)
        return self.sql_template.format(*operands)


@dataclass
class OperatorRegistry:
    """Unified registry for SQL operators. ``(vtl_token, arity/dtype)``"""

    _operators: Dict[Tuple[str, int], SQLOperator] = field(default_factory=dict)
    _typed_overrides: Dict[Tuple[str, type], SQLOperator] = field(default_factory=dict)

    def register(
        self, vtl_token: str, sql_template: str, *, arity: int = 0, is_prefix: bool = False
    ) -> "OperatorRegistry":
        """Register a simple operator with just a template.

        Args:
            vtl_token: The VTL operator token (from tokens.py).
            sql_template: SQL template with ``{0}``, ``{1}`` placeholders.
            arity: Number of operands (1=unary, 2=binary, 0=auto-detect from
                template placeholder count).
            is_prefix: Whether this is a prefix operator (e.g. ``-x``).
        """
        if arity == 0:
            arity = sql_template.count("{") - sql_template.count("{{") * 2
            if arity <= 0:
                arity = 1  # e.g. "RANK()" with no placeholders
        self._operators[(vtl_token, arity)] = SQLOperator(
            sql_template=sql_template, is_prefix=is_prefix
        )
        return self

    def register_custom(
        self, vtl_token: str, operator: SQLOperator, *, arity: int = 0
    ) -> "OperatorRegistry":
        """Register a custom-generated operator."""
        self._operators[(vtl_token, arity)] = operator
        return self

    def register_typed(
        self, vtl_token: str, data_type: type, sql_template: str
    ) -> "OperatorRegistry":
        """Register a type-specific operator variant."""
        self._typed_overrides[(vtl_token, data_type)] = SQLOperator(sql_template=sql_template)
        return self

    def has_typed(self, vtl_token: str, data_type: type) -> bool:
        """Check if a type-specific override exists."""
        return (vtl_token, data_type) in self._typed_overrides

    def is_registered(self, vtl_token: str) -> bool:
        """Check if any operator variant is registered for this token."""
        return any(tok == vtl_token for tok, _ in self._operators)

    def sql(self, vtl_token: str, *operands: Any, data_type: Optional[type] = None) -> str:
        """Generate SQL, resolving by type override → arity → fallback.

        For unregistered operators, falls back to ``TOKEN(operands)`` style.
        """
        if data_type is not None:
            typed_op = self._typed_overrides.get((vtl_token, data_type))
            if typed_op:
                return typed_op.sql(*operands)
        n = len(operands)
        # Try exact arity match first, then arity-0 (default / custom)
        operator = self._operators.get((vtl_token, n)) or self._operators.get((vtl_token, 0))
        if operator is not None:
            return operator.sql(*operands)
        # Fallback: function-call syntax for unregistered operators
        return f"{vtl_token.upper()}({', '.join(operands)})"


def _signed(sign: str) -> Callable[[str], str]:
    """Writes a sign before an operand. A signed operand goes in parentheses, since two signs
    together (--) start an SQL comment."""

    def generate(operand: str) -> str:
        if operand.lstrip().startswith(("-", "+")):
            return f"{sign}({operand})"
        return f"{sign}{operand}"

    return generate


def _param_min_sql(
    value: Optional[str], *, op: str, param_name: str, min_val: int
) -> Optional[str]:
    """Guard an integer parameter read from the data with its minimum value (VTL 2-1-18-1).

    A literal parameter is checked by the semantic analysis before any SQL runs.
    """
    if value is None or value == "NULL":
        return value
    return f"vtl_param_min({value}, {min_val}, '{op}', '{param_name}')"


def _create_default_registry() -> OperatorRegistry:
    ops = OperatorRegistry()

    # Binary operators
    # Arithmetic
    ops.register(tokens.PLUS, "({0} + {1})")
    ops.register(tokens.MINUS, "({0} - {1})")
    ops.register(tokens.MULT, "({0} * {1})")
    ops.register(tokens.DIV, "vtl_div({0}, {1})")
    ops.register(tokens.MOD, "vtl_mod({0}, {1})")
    # Comparison
    ops.register(tokens.EQ, "({0} = {1})")
    ops.register(tokens.NEQ, "({0} <> {1})")
    ops.register(tokens.GT, "({0} > {1})")
    ops.register(tokens.LT, "({0} < {1})")
    ops.register(tokens.GTE, "({0} >= {1})")
    ops.register(tokens.LTE, "({0} <= {1})")
    # Logical
    ops.register(tokens.AND, "({0} AND {1})")
    ops.register(tokens.OR, "({0} OR {1})")
    ops.register_custom(
        tokens.XOR,
        SQLOperator(
            sql_template="",
            custom_generator=lambda a, b: f"(({a} AND NOT {b}) OR (NOT {a} AND {b}))",
        ),
    )
    ops.register(tokens.IN, "({0} IN {1})")
    ops.register(tokens.NOT_IN, "({0} NOT IN {1})")
    # String
    ops.register(tokens.CONCAT, "({0} || {1})")
    # Numeric functions (come through BinOp AST)
    ops.register(tokens.POWER, "vtl_power({0}, {1})")
    ops.register(tokens.LOG, "vtl_log({0}, {1})")  # macro internally calls LOG(base, value)
    # The index of random read from a Component, as in a join apply, is checked by the query
    ops.register(tokens.RANDOM, "vtl_random({0}, vtl_random_index({1}))")
    # Conditional (come through BinOp AST)
    ops.register(tokens.NVL, "COALESCE({0}, {1})")
    # Date/Time
    ops.register(tokens.DATEDIFF, "ABS(DATE_DIFF('day', {0}, {1}))")
    # String matching
    ops.register(tokens.CHARSET_MATCH, "regexp_full_match({0}, {1})")
    # TimePeriod ordering — vtl_period_* comparison macros
    _tp_ordering = [(tokens.GT, "gt"), (tokens.GTE, "ge"), (tokens.LT, "lt"), (tokens.LTE, "le")]
    for _tok, _suffix in _tp_ordering:
        ops.register_typed(
            _tok,
            TimePeriod,
            f"vtl_period_{_suffix}(vtl_period_parse({{0}}), vtl_period_parse({{1}}))",
        )
    # TimePeriod datediff
    ops.register_typed(
        tokens.DATEDIFF,
        TimePeriod,
        "vtl_tp_datediff(vtl_period_parse({0}), vtl_period_parse({1}))",
    )
    # Duration comparison — magnitude ordering via vtl_duration_to_int
    for _tok in [tokens.GT, tokens.GTE, tokens.LT, tokens.LTE, tokens.EQ, tokens.NEQ]:
        ops.register_typed(
            _tok,
            Duration,
            f"(vtl_duration_to_int({{0}}) {_tok} vtl_duration_to_int({{1}}))",
        )

    # Unary operators
    # Arithmetic functions
    for _sign in (tokens.PLUS, tokens.MINUS):
        ops.register_custom(
            _sign,
            SQLOperator(
                sql_template=f"{_sign}{{0}}", is_prefix=True, custom_generator=_signed(_sign)
            ),
            arity=1,
        )
    ops.register(tokens.CEIL, "CAST(CEIL({0}) AS BIGINT)")
    ops.register(tokens.FLOOR, "CAST(FLOOR({0}) AS BIGINT)")
    ops.register(tokens.ABS, "ABS({0})")
    ops.register(tokens.EXP, "vtl_finite(EXP({0}), 'exp')")
    ops.register(tokens.LN, "vtl_ln({0})")
    ops.register(tokens.SQRT, "vtl_sqrt({0})")
    # Logical. NOT goes in parentheses: IS NULL, BETWEEN, IN and the comparisons bind tighter
    # than NOT, so wrapping NOT x would apply them to x alone (issue #1282)
    ops.register(tokens.NOT, "(NOT {0})", is_prefix=True)
    # String functions
    ops.register(tokens.LEN, "LENGTH({0})")
    ops.register(tokens.TRIM, "TRIM({0})")
    ops.register(tokens.LTRIM, "LTRIM({0})")
    ops.register(tokens.RTRIM, "RTRIM({0})")
    ops.register(tokens.UCASE, "UPPER({0})")
    ops.register(tokens.LCASE, "LOWER({0})")
    # Null check
    ops.register(tokens.ISNULL, "({0} IS NULL)")
    # Date extraction — generic (Date) and TimePeriod overrides
    ops.register(tokens.YEAR, "YEAR({0})")
    ops.register(tokens.MONTH, "MONTH({0})")
    ops.register(tokens.DAYOFMONTH, "DAY({0})")
    ops.register(tokens.DAYOFYEAR, "DAYOFYEAR({0})")
    ops.register_typed(tokens.YEAR, TimePeriod, "CAST(vtl_period_parse({0}).year AS BIGINT)")
    ops.register_typed(tokens.MONTH, TimePeriod, "vtl_tp_getmonth(vtl_period_parse({0}))")
    ops.register_typed(tokens.DAYOFMONTH, TimePeriod, "vtl_tp_dayofmonth(vtl_period_parse({0}))")
    ops.register_typed(tokens.DAYOFYEAR, TimePeriod, "vtl_tp_dayofyear(vtl_period_parse({0}))")
    # Duration conversion functions
    ops.register(tokens.DAYTOYEAR, "vtl_daytoyear({0})")
    ops.register(tokens.DAYTOMONTH, "vtl_daytomonth({0})")
    ops.register(tokens.YEARTODAY, "vtl_yeartoday({0})")
    ops.register(tokens.MONTHTODAY, "vtl_monthtoday({0})")

    # Aggregate and Analytic operators
    ops.register(tokens.SUM, "SUM({0})")
    ops.register(tokens.AVG, "AVG({0})")
    ops.register(tokens.COUNT, "COUNT({0})")
    ops.register(tokens.MIN, "MIN({0})")
    ops.register(tokens.MAX, "MAX({0})")
    ops.register(tokens.MEDIAN, "MEDIAN({0})")
    ops.register(tokens.STDDEV_POP, "STDDEV_POP({0})")
    ops.register(tokens.STDDEV_SAMP, "STDDEV_SAMP({0})")
    ops.register(tokens.VAR_POP, "VAR_POP({0})")
    ops.register(tokens.VAR_SAMP, "VAR_SAMP({0})")
    # Window-only analytics
    ops.register(tokens.FIRST_VALUE, "FIRST_VALUE({0})")
    ops.register(tokens.LAST_VALUE, "LAST_VALUE({0})")
    ops.register(tokens.LAG, "LAG({0})")
    ops.register(tokens.LEAD, "LEAD({0})")
    ops.register(tokens.RANK, "RANK()")
    ops.register(tokens.RATIO_TO_REPORT, "RATIO_TO_REPORT({0})")

    # Parameterized operators
    # Comparison
    ops.register(tokens.BETWEEN, "({0} BETWEEN {1} AND {2})")

    # ROUND/TRUNC require DOUBLE when precision is not constant in DuckDB.
    def _precision_generator(sql_fn: str) -> Callable[..., str]:
        def gen(*args: Optional[str]) -> str:
            without_digits = len(args) < 2 or args[1] is None
            precision = "0" if without_digits else str(args[1])
            expr = f"{sql_fn}(CAST({args[0]} AS DOUBLE), COALESCE(CAST({precision} AS INTEGER), 0))"
            if without_digits:
                return f"CAST({expr} AS BIGINT)"
            # Number result: normalize to the configured significant digits so
            # both engines' round/trunc agree bit-for-bit (issue #985)
            return numeric_rounding_sql(expr)

        return gen

    for _tok, _fn in [(tokens.ROUND, "vtl_round"), (tokens.TRUNC, "TRUNC")]:
        ops.register_custom(
            _tok,
            SQLOperator(
                sql_template=f"{_fn}({{0}}, CAST({{1}} AS INTEGER))",
                custom_generator=_precision_generator(_fn),
            ),
        )

    def _instr_generator(*args: Optional[str]) -> str:
        """Generate SQL for VTL instr(string, pattern, start, occurrence)."""
        params = []
        params.append(str(args[0]) if len(args) > 0 and args[0] is not None else "NULL")
        params.append(str(args[1]) if len(args) > 1 and args[1] is not None else "NULL")
        start_arg = args[2] if len(args) > 2 and args[2] is not None else None
        start_arg = _param_min_sql(start_arg, op="instr", param_name="Start", min_val=1)
        params.append(str(start_arg) if start_arg is not None else "NULL")
        occur_arg = args[3] if len(args) > 3 and args[3] is not None else None
        occur_arg = _param_min_sql(occur_arg, op="instr", param_name="Occurrence", min_val=1)
        params.append(str(occur_arg) if occur_arg is not None else "NULL")

        return f"vtl_instr({', '.join(params)})"

    ops.register_custom(
        tokens.INSTR,
        SQLOperator(
            sql_template="INSTR({0}, {1})",
            custom_generator=_instr_generator,
        ),
    )
    ops.register(tokens.LOG, "vtl_log({0}, {1})")
    ops.register(tokens.POWER, "vtl_power({0}, {1})")

    # Multi-parameter operations
    def _substr_generator(*args: Optional[str]) -> str:
        """Generate SQL for VTL substr with defaulted start/length."""
        if len(args) == 1:
            return str(args[0])
        string_arg = str(args[0])
        start = _param_min_sql(
            args[1] if len(args) > 1 else None, op="substr", param_name="Start", min_val=1
        )
        start_sql = "1" if start is None or start == "NULL" else f"COALESCE({start}, 1)"
        length = _param_min_sql(
            args[2] if len(args) > 2 else None, op="substr", param_name="Length", min_val=0
        )
        if length is None or length == "NULL":
            return f"SUBSTR({string_arg}, {start_sql})"
        return f"SUBSTR({string_arg}, {start_sql}, COALESCE({length}, LENGTH({string_arg})))"

    ops.register_custom(
        tokens.SUBSTR,
        SQLOperator(
            sql_template="SUBSTR({0}, {1}, {2})",
            custom_generator=_substr_generator,
        ),
    )

    def _replace_generator(*args: Optional[str]) -> str:
        """Generate SQL for VTL replace with null/default handling."""
        if any(a == "NULL" for a in args if a is not None):
            return "CAST(NULL AS VARCHAR)"
        if len(args) < 2 or args[1] is None:
            return str(args[0]) if args else "''"
        string_arg = str(args[0])
        pattern_arg = str(args[1])
        if len(args) < 3 or args[2] is None:
            return f"REPLACE({string_arg}, {pattern_arg}, '')"
        return f"REPLACE({string_arg}, {pattern_arg}, {args[2]})"

    ops.register_custom(
        tokens.REPLACE,
        SQLOperator(
            sql_template="REPLACE({0}, {1}, {2})",
            custom_generator=_replace_generator,
        ),
    )

    # Set operations — join multiple subqueries with the SQL set operator
    def _set_op_generator(sql_keyword: str) -> Callable[..., str]:
        def gen(*queries: str) -> str:
            return f" {sql_keyword} ".join(f"({q})" for q in queries)

        return gen

    ops.register_custom(
        tokens.UNION,
        SQLOperator(sql_template="", custom_generator=_set_op_generator("UNION ALL")),
    )
    ops.register_custom(
        tokens.INTERSECT,
        SQLOperator(sql_template="", custom_generator=_set_op_generator("INTERSECT")),
    )
    ops.register_custom(
        tokens.SETDIFF,
        SQLOperator(sql_template="", custom_generator=_set_op_generator("EXCEPT")),
    )
    ops.register_custom(
        tokens.SYMDIFF,
        SQLOperator(sql_template="SYMDIFF", requires_context=True),
    )

    return ops


# Global registry instance
registry = _create_default_registry()

# Equality-based comparisons honouring the Number tolerance. Strict ``>`` and
# ``<`` stay exact, mirroring the documented COMPARISON_ABSOLUTE_THRESHOLD scope.
_NUMBER_TOLERANCE_MACROS: Dict[str, str] = {
    tokens.EQ: "vtl_num_eq",
    tokens.NEQ: "vtl_num_eq",
    tokens.GTE: "vtl_num_ge",
    tokens.LTE: "vtl_num_le",
}

NUMBER_TOLERANCE_OPS: Set[str] = set(_NUMBER_TOLERANCE_MACROS)


def is_number_comparison(*data_types: Optional[type]) -> bool:
    known = {dt for dt in data_types if dt is not None}
    return Number in known and known <= {Number, Integer}


def number_tolerance_sql(op: str, left: str, right: str) -> Optional[str]:
    digits = get_effective_comparison_digits()
    if digits is None:
        return None
    macro = _NUMBER_TOLERANCE_MACROS[op]
    # Relative tolerance of _get_rel_tol, written straight out as a literal so the
    # value DuckDB parses is the nearest double to 5 * 10^-digits exactly.
    expr = f"{macro}({left}, {right}, 5e-{digits})"
    return f"(NOT {expr})" if op == tokens.NEQ else f"({expr})"


# Binary arithmetic whose Number results are rounded per operation to the
# configured significant digits, mirroring the pandas engine kernel (issue #985).
ROUNDED_NUMERIC_OPS: Set[str] = {
    tokens.PLUS,
    tokens.MINUS,
    tokens.MULT,
    tokens.DIV,
    tokens.MOD,
    tokens.POWER,
}


def numeric_rounding_sql(sql: str) -> str:
    """Wrap an arithmetic expression in the significant-digits rounding macro.

    Reads OUTPUT_NUMBER_SIGNIFICANT_DIGITS at SQL-generation time (once per
    ``run()``, like the comparison tolerance); disabled (-1) leaves the raw
    float64 expression untouched.
    """
    digits = get_effective_numeric_digits()
    if digits is None:
        return sql
    return f"vtl_round_sig({sql}, {digits})"


# DuckDB's ``regexp_*`` functions use Google's RE2 library, which deliberately
# omits regex features that cannot be matched in linear time: lookaround
# assertions, atomic groups, conditionals and backreferences. Python's ``re``
# module (used by the legacy engine) supports them all.
#
# Patterns RE2 can compile keep using the native ``regexp_full_match`` (fast
# path). Literal patterns using RE2-unsupported constructs are routed to the
# :func:`match_characters` Python UDF, which mirrors ``regexp_full_match``
# (whole-string match, NULL-in/NULL-out) using ``re``.

# SQL function names emitted by the transpiler for match_characters.
NATIVE_MATCH_FUNCTION = "regexp_full_match"
FALLBACK_MATCH_FUNCTION = "vtl_match_characters"

# Group prefixes RE2 cannot compile: lookahead (?= (?!, lookbehind (?<= (?<!,
# atomic groups (?>, and conditionals (?(.
_RE2_UNSUPPORTED_GROUPS = ("(?=", "(?!", "(?<=", "(?<!", "(?>", "(?(")

# Named backreference spellings (numeric backreferences are detected separately
# so character-class contents and escapes are handled correctly).
_NAMED_BACKREFERENCES = ("(?P=", "\\k<", "\\k'", "\\k{")


@lru_cache(maxsize=256)
def _compiled(pattern: str) -> "re.Pattern[str]":
    """Compile and cache a regex pattern."""
    return re.compile(pattern)


def match_characters(value: Optional[str], pattern: Optional[str]) -> Optional[bool]:
    """Full-match ``value`` against ``pattern`` using Python's ``re`` module.

    Mirrors DuckDB's ``regexp_full_match`` (the whole string must match) but with
    Python/PCRE regex semantics, so patterns using constructs RE2 rejects behave
    the same as in the legacy engine. Returns ``None`` for NULL inputs.
    """
    if value is None or pattern is None:
        return None
    return _compiled(pattern).fullmatch(value) is not None


def _has_numeric_backreference(pattern: str) -> bool:
    """Return True if ``pattern`` contains a ``\\1``-``\\9`` backreference.

    Escapes are skipped in pairs and character-class contents are ignored, so a
    ``\\d`` or a ``[\\1]`` octal escape is not mistaken for a backreference.
    """
    in_class = False
    i = 0
    n = len(pattern)
    while i < n:
        char = pattern[i]
        if char == "\\":
            nxt = pattern[i + 1] if i + 1 < n else ""
            if not in_class and nxt in "123456789":
                return True
            i += 2
            continue
        if char == "[" and not in_class:
            in_class = True
        elif char == "]" and in_class:
            in_class = False
        i += 1
    return False


def is_re2_incompatible(pattern: str) -> bool:
    """Return True when ``pattern`` uses regex features DuckDB's RE2 rejects.

    Detection errs toward the native engine: only clearly RE2-unsupported
    constructs (lookaround, atomic groups, conditionals and backreferences)
    trigger the fallback, so RE2-compatible patterns keep using the faster
    native ``regexp_full_match``. Possessive quantifiers are not detected
    (ambiguous to identify reliably); such patterns surface RE2's own error.
    """
    if any(token in pattern for token in _RE2_UNSUPPORTED_GROUPS):
        return True
    if any(token in pattern for token in _NAMED_BACKREFERENCES):
        return True
    return _has_numeric_backreference(pattern)


# Python UDFs casting a text and a time to a time period and telling whether a text is a time,
# as the pandas engine reads them
TIME_PERIOD_CAST_FUNCTION = "vtl_text_to_period"
TIME_TO_PERIOD_FUNCTION = "vtl_time_to_period"
TIME_CHECK_FUNCTION = "vtl_is_time"
CAST_MASK_FUNCTION = "vtl_cast_mask"
# The time period casts, the casts with a mask and the error() that the SQL of a cast to date or
# to time and other checks call raise a data point error, so an operand that calls them is
# computed over all its data points, as one that calls a SQL macro that raises (issue #1352)
RAISING_FUNCTIONS = (
    TIME_PERIOD_CAST_FUNCTION,
    TIME_TO_PERIOD_FUNCTION,
    CAST_MASK_FUNCTION,
    "error",
)
# A call of one of them: the name before a parenthesis, outside a string literal and a quoted
# name, which a group of their own keeps from matching
_RAISING_CALL = re.compile(
    r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|\b(" + "|".join(RAISING_FUNCTIONS) + r")\s*\(",
    re.IGNORECASE,
)


def calls_raising_function(sql: str) -> bool:
    """Whether ``sql`` calls a function of RAISING_FUNCTIONS."""
    return any(match.group(1) for match in _RAISING_CALL.finditer(sql))


def text_to_period(value: str) -> Optional[str]:
    """The canonical text of the Time_Period that a text casts to, as the pandas engine casts
    it: also a start/end interval of a whole period and a date written without zeros (issue
    #1352). None when the text is no time period."""
    try:
        return str(TimePeriod.explicit_cast(value, String))
    except Exception:
        return None


def _cast_text_to_period(value: str) -> str:
    """text_to_period of a value, where a text that is no time period raises VTL error 2-1-5-1,
    which _map_vtl_macro_error turns into the RunTimeError of the pandas engine."""
    period = text_to_period(value)
    if period is None:
        raise CastMaskError(f"VTL 2-1-5-1 Time_Period {value}")
    return period


def _cast_time_to_period(value: str) -> str:
    """The Time_Period that a time casts to, as the pandas engine casts it, in the form the
    loaders give it, and only with a year from 1000 (issue #1352). A time that is no period
    raises the error of _map_vtl_macro_error that gives the RunTimeError 2-1-5-1."""
    try:
        return str(TimePeriod.explicit_cast(value, TimeInterval))
    except Exception:
        raise CastMaskError(f"Cannot determine period for interval: {value}") from None


def register_time_functions(conn: duckdb.DuckDBPyConnection) -> None:
    """Register the time period cast and time check UDFs on a DuckDB connection (issue #1192).

    They apply the casts and the checks of the pandas engine, so both engines accept the same
    texts as time periods and times. Idempotent, as register_regex_functions.
    """
    with contextlib.suppress(duckdb.Error):
        conn.create_function(TIME_PERIOD_CAST_FUNCTION, _cast_text_to_period, [VARCHAR], VARCHAR)
    with contextlib.suppress(duckdb.Error):
        conn.create_function(TIME_TO_PERIOD_FUNCTION, _cast_time_to_period, [VARCHAR], VARCHAR)
    with contextlib.suppress(duckdb.Error):
        conn.create_function(TIME_CHECK_FUNCTION, TimeInterval.check, [VARCHAR], BOOLEAN)


# The scalar types by the names that the transpiler and the pandas engine give them
_MASK_TYPE_NAMES: Dict[str, Any] = {
    **SCALAR_TYPES,
    **{data_type.__name__: data_type for data_type in SCALAR_TYPES.values()},
}


class CastMaskError(Exception):
    """Carries VTL error 2-1-5-3 out of the vtl_cast_mask UDF, or 2-1-5-1 out of the time
    period cast UDF, in the message of the error that DuckDB raises, to _map_vtl_macro_error."""


def _cast_mask_text(value: str, from_name: str, to_name: str, mask: str) -> str:
    """The text of a value cast with a mask, in the form the DuckDB engine keeps the target
    type. A value that the mask does not describe raises VTL error 2-1-5-3, which
    _map_vtl_macro_error turns into the RunTimeError of the pandas engine."""
    from_type: Type[ScalarType] = _MASK_TYPE_NAMES[from_name]
    to_type: Type[ScalarType] = _MASK_TYPE_NAMES[to_name]
    source: Any = value
    if from_type is Number:
        source = float(value)
    elif from_type is Integer:
        source = int(value)
    try:
        result = cast_with_mask(source, from_type, to_type, mask)
    except RunTimeError:
        types = f"{SCALAR_TYPES_CLASS_REVERSE[from_type]}|~|{SCALAR_TYPES_CLASS_REVERSE[to_type]}"
        raise CastMaskError(f"VTL 2-1-5-3 {types}|~|{mask}|~|{value}|~|") from None
    return repr(result) if isinstance(result, float) else str(result)


def register_cast_mask_function(conn: duckdb.DuckDBPyConnection) -> None:
    """Register the mask cast UDF on a DuckDB connection. Idempotent, as
    register_regex_functions."""
    with contextlib.suppress(duckdb.Error):
        conn.create_function(
            CAST_MASK_FUNCTION, _cast_mask_text, [VARCHAR, VARCHAR, VARCHAR, VARCHAR], VARCHAR
        )


def register_regex_functions(conn: duckdb.DuckDBPyConnection) -> None:
    """Register the Python regex fallback UDF on a DuckDB connection.

    Idempotent: re-registering the function on the same connection is a no-op.
    """
    # Re-registering on the same connection raises; suppress to stay idempotent.
    with contextlib.suppress(duckdb.Error):
        conn.create_function(
            FALLBACK_MATCH_FUNCTION,
            match_characters,
            [VARCHAR, VARCHAR],
            BOOLEAN,
        )
