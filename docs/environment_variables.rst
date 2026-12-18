Environment Variables
#####################

VTL Engine uses environment variables to configure number handling, the DuckDB execution
engine, and S3 connectivity. All variables are optional and have sensible defaults.

Number Handling
***************

These variables control how VTL Engine handles floating-point precision in numeric operations, comparison operators, and output formatting.

.. important::
    IEEE 754 float64 guarantees **15 significant decimal digits** (DBL_DIG = 15).
    The valid range of 6-15 reflects the practical precision limits of double-precision floating point.

``COMPARISON_ABSOLUTE_THRESHOLD``
=================================

Controls the significant digits used for Number comparison operations (``=``, ``<>``, ``>=``, ``<=``, ``between``).

This covers the comparisons in hierarchical rulesets as well, so ``check_hierarchy`` does not
report an imbalance that falls below the threshold, and ``hierarchy`` returns once a data point
that several rules compute with Number values equal within the threshold, with the values of the
last of those rules in the ruleset. Strict ``>`` and ``<`` are always exact: the tolerance only ever affects
whether two values count as *equal*.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Value
     - Behaviour
   * - Not defined
     - Uses default value of **15** significant digits
   * - ``6`` to ``15``
     - Uses the specified number of significant digits
   * - ``-1``
     - Disables tolerance (comparisons become exact)

The tolerance is calculated as: ``0.5 * 10^(-(N-1))`` where N is the number of significant digits.

For the default of 15, this gives a relative tolerance of ``5e-15``, which filters floating-point
arithmetic artifacts while preserving meaningful differences. Two values ``a`` and ``b`` count as
equal when ``|a - b| <= tolerance * max(|a|, |b|)``.

.. note::
    Comparing values that are not exactly equal costs more than a plain comparison, since the
    tolerance has to be evaluated. Setting the variable to ``-1`` removes that work entirely.

.. _output_number_significant_digits:

``OUTPUT_NUMBER_SIGNIFICANT_DIGITS``
====================================

Controls the significant digits used for, in **both** execution engines:

1. **Numeric operations**: every binary arithmetic result (``+``, ``-``, ``*``, ``/``,
   ``mod``, ``power``) is computed in float64 and rounded to N significant digits
   (round-half-even).
2. **CSV output**: formatting of Number values when writing to CSV files
   (datasets and ``_scalars.csv``).

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Value
     - Behaviour
   * - Not defined
     - Uses default value of **15** significant digits
   * - ``6`` to ``15``
     - Uses the specified number of significant digits
   * - ``-1``
     - Disables both the per-operation rounding (raw float64 arithmetic) and the
       output formatting (Python/pandas default rendering)

For output formatting, this variable controls the ``float_format`` parameter in pandas ``to_csv``,
using the general format specifier (e.g., ``%.15g``) which automatically switches between fixed
and exponential notation. When running with ``use_duckdb=True``, the same setting drives both the
per-operation rounding and the text rendering of Number columns in the CSV files written by the
DuckDB engine, so both execution backends produce identical results and identical CSV output.

DuckDB Engine
*************

These variables tune the DuckDB execution engine (:doc:`duckdb_engine`) when ``use_duckdb=True``.
They have no effect on the default pandas backend.

``VTL_MEMORY_LIMIT``
====================

Maximum memory the DuckDB engine may consume.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Value
     - Behaviour
   * - Not defined
     - Uses DuckDB's built-in default of **80%** of system RAM
   * - ``"80%"`` (or any percentage)
     - Deferred to DuckDB's built-in default of 80% of system RAM; percentages
       other than the default are not computed
   * - ``"8GB"`` / ``"8192MB"`` / ``"8388608KB"``
     - Absolute size in GB / MB / KB
   * - integer
     - Absolute size in bytes

When DuckDB exceeds this limit it spills to ``VTL_TEMP_DIRECTORY``.

``VTL_THREADS``
===============

Number of threads a run may use. It applies to both engines: the pandas engine runs its
aggregations, its analytic operators and ``eval`` in DuckDB, and reads CSV files on that
number of threads (pandas 3.1 or later reads a file of 5 MB or more on several threads).

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Value
     - Behaviour
   * - Not defined
     - Uses default value of **1**: DuckDB starts no thread of its own
   * - integer ``>= 1``
     - Use exactly that many threads

On DuckDB 2 or later, the async threads of DuckDB, which upload the result files to an S3
``output_folder``, follow the same value: there are as many as worker threads, one less than
``VTL_THREADS``.

A DataFrame with Arrow-backed columns is handed to DuckDB as an Arrow table, which is made
on that number of threads too.

``VTL_TEMP_DIRECTORY``
======================

Directory where DuckDB writes spill files when memory is exceeded, and where the
file-backed database lives when :ref:`vtl_use_in_memory_db` is disabled. When unset, the
engine falls back to Python's
`tempfile.gettempdir() <https://docs.python.org/3/library/tempfile.html#tempfile.gettempdir>`_,
which resolves in this order:

1. The directory named by the ``TMPDIR`` environment variable
2. The directory named by the ``TEMP`` environment variable
3. The directory named by the ``TMP`` environment variable
4. A platform-specific location:

   - **Linux/POSIX**: ``/tmp``, ``/var/tmp``, ``/usr/tmp`` (in that order)
   - **Windows**: ``C:\TEMP``, ``C:\TMP``, ``\TEMP``, ``\TMP`` (in that order)
   - **macOS**: typically ``/var/folders/`` or ``~/Library/Caches/``

5. The current working directory as a last resort

The engine creates a unique sub-directory per session under the resolved location and
removes it when the connection closes.

``VTL_MAX_TEMP_DIRECTORY_SIZE``
===============================

Caps the total disk space DuckDB may use for spill-to-disk.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Value
     - Behaviour
   * - Not defined / empty
     - No cap; DuckDB may use all available disk space in ``VTL_TEMP_DIRECTORY``
   * - ``"100GB"`` / ``"500MB"``
     - Absolute size cap; queries that would exceed it fail

.. _vtl_use_in_memory_db:

``VTL_USE_IN_MEMORY_DB``
========================

Selects the DuckDB storage backend.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Value
     - Behaviour
   * - Not defined / ``"1"`` / ``"true"``
     - Use an in-memory database (default)
   * - ``"0"`` / any other value
     - Use a file-backed database under ``VTL_TEMP_DIRECTORY`` (recommended for very large
       datasets that approach available RAM)

``VTL_SKIP_LOAD_VALIDATION``
============================

Skips the post-load validation that the DuckDB engine runs after each table is created
(no-duplicates, temporal column format, DWI cardinality). Intended for benchmarking; do
not use in production.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Value
     - Behaviour
   * - Not defined / empty
     - Validation runs (default)
   * - ``"1"`` / ``"true"`` / ``"yes"``
     - Validation is skipped

S3 Configuration
****************

S3 URIs (``s3://...``) are read by DuckDB's built-in
`httpfs <https://duckdb.org/docs/extensions/httpfs/s3api.html>`_ extension when
``use_duckdb=True``; the AWS environment variables below are picked up automatically.

``AWS_ACCESS_KEY_ID``
=====================

The access key ID for AWS authentication.

``AWS_SECRET_ACCESS_KEY``
=========================

The secret access key for AWS authentication.

``AWS_SESSION_TOKEN``
=====================

(Optional) Session token for temporary AWS credentials.

``AWS_DEFAULT_REGION``
======================

(Optional) Default AWS region for S3 operations.

``AWS_ENDPOINT_URL``
====================

(Optional) Custom endpoint URL for S3-compatible storage services (e.g., MinIO, LocalStack).

For more details on AWS configuration, see the
`boto3 documentation <https://boto3.amazonaws.com/v1/documentation/api/latest/guide/configuration.html#using-environment-variables>`_.

Examples
********

Setting comparison threshold
============================

.. code-block:: bash

    # Use 10 significant digits for more lenient comparisons (tolerance ~5e-10)
    export COMPARISON_ABSOLUTE_THRESHOLD=10

    # Use maximum precision (default, tolerance ~5e-15)
    export COMPARISON_ABSOLUTE_THRESHOLD=15

    # Disable tolerance-based comparison (exact floating-point comparison)
    export COMPARISON_ABSOLUTE_THRESHOLD=-1

Controlling numeric precision
=============================

.. code-block:: bash

    # Use 10 significant digits for arithmetic and output
    export OUTPUT_NUMBER_SIGNIFICANT_DIGITS=10

    # Use maximum precision (default)
    export OUTPUT_NUMBER_SIGNIFICANT_DIGITS=15

    # Disable precision limiting (use Python/pandas defaults)
    export OUTPUT_NUMBER_SIGNIFICANT_DIGITS=-1

Tuning the DuckDB engine
========================

.. code-block:: bash

    # Cap memory at 16 GB and use 4 threads
    export VTL_MEMORY_LIMIT=16GB
    export VTL_THREADS=4

    # Use a file-backed database under a custom spill directory, capped at 200 GB
    export VTL_USE_IN_MEMORY_DB=0
    export VTL_TEMP_DIRECTORY=/var/lib/vtlengine/duckdb-spill
    export VTL_MAX_TEMP_DIRECTORY_SIZE=200GB

Using S3 with environment variables
====================================

.. code-block:: bash

    # Set AWS credentials
    export AWS_ACCESS_KEY_ID=your_access_key
    export AWS_SECRET_ACCESS_KEY=your_secret_key
    export AWS_DEFAULT_REGION=eu-west-1

.. code-block:: python

    from vtlengine import run

    result = run(
        script="DS_r := DS_1;",
        data_structures=data_structures,
        datapoints="s3://my-bucket/input/DS_1.csv",
        output_folder="s3://my-bucket/output/",
        use_duckdb=True,
    )

Using a custom S3 endpoint
===========================

.. code-block:: bash

    # For S3-compatible services (MinIO, LocalStack)
    export AWS_ENDPOINT_URL=http://localhost:9000
    export AWS_ACCESS_KEY_ID=minioadmin
    export AWS_SECRET_ACCESS_KEY=minioadmin
