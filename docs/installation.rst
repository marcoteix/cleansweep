Installation
============

CleanSweep runs on Linux and macOS. Besides its Python packages, it uses these
programs:

- `bcftools <https://samtools.github.io/bcftools/>`_, to read VCF files;
- `MUMmer <https://mummer4.github.io>`_ (``nucmer``, ``show-coords`` and
  ``show-snps``), in ``cleansweep prepare``;
- `BWA <https://github.com/lh3/bwa>`_ and `samtools <https://www.htslib.org>`_,
  in ``cleansweep align``.

You also need `Pilon <https://github.com/broadinstitute/pilon>`_ to call
variants. Pilon is not installed with CleanSweep.

From Bioconda
-------------

This is the easiest option. It installs CleanSweep and all the programs above.
Pilon is added to the same environment:

.. code-block:: bash

   conda create -n cleansweep -c conda-forge -c bioconda cleansweep pilon
   conda activate cleansweep
   cleansweep --help

From source
-----------

Install the programs with conda, then install CleanSweep with ``pip``:

.. code-block:: bash

   git clone https://github.com/marcoteix/cleansweep.git
   cd cleansweep
   conda create -n cleansweep -c conda-forge -c bioconda \
       python=3.12 bcftools mummer4 bwa samtools pilon
   conda activate cleansweep
   pip install .

To work on CleanSweep itself, install it in editable mode with the test
dependencies, and run the tests:

.. code-block:: bash

   pip install -e ".[test]"
   pytest

To build this documentation:

.. code-block:: bash

   pip install ".[docs]"
   sphinx-build docs docs/_build/html

With Docker
-----------

The Docker image contains CleanSweep, bcftools, MUMmer, BWA and samtools (not
Pilon). Images are tagged with the CleanSweep release, for example
``v1.0.0``:

.. code-block:: bash

   docker pull marcoteix/cleansweep:v1.0.0

Mount the folder with your data and run commands inside the container:

.. code-block:: bash

   docker run --rm -v "$PWD":/data -w /data marcoteix/cleansweep:v1.0.0 \
       cleansweep prepare target.fa --background other.fa --output prepare

On Linux, if CleanSweep cannot write to the mounted folder, add
``--user $(id -u):$(id -g)`` to ``docker run``.
