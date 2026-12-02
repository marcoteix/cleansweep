FROM mambaorg/micromamba:2.0

LABEL version="1.0.0"
LABEL software="CleanSweep"
LABEL software.version="CleanSweep v1.0.0"
LABEL description="Image containing CleanSweep v1.0.0 and dependencies."
LABEL maintainer="Marco Teixeira"
LABEL maintainer.email="mcarvalh@broadinstitute.org"
LABEL maintainer.institution="Broad Institute of MIT and Harvard"

# Copy requirements file
COPY --chown=$MAMBA_USER:$MAMBA_USER requirements.txt /tmp/requirements.txt

# Copy CleanSweep
RUN mkdir /tmp/cleansweep
COPY --chown=$MAMBA_USER:$MAMBA_USER cleansweep /tmp/cleansweep/cleansweep
COPY --chown=$MAMBA_USER:$MAMBA_USER pyproject.toml /tmp/cleansweep
COPY --chown=$MAMBA_USER:$MAMBA_USER LICENSE /tmp/cleansweep
COPY --chown=$MAMBA_USER:$MAMBA_USER README.md /tmp/cleansweep


# Setup environment. BWA and samtools are needed by `cleansweep align`.
RUN micromamba install -y -n base -f /tmp/requirements.txt && \
    micromamba install -y -n base -c conda-forge -c bioconda bwa=0.7.19 samtools=1.21 && \
    micromamba clean --all --yes;

ARG MAMBA_DOCKERFILE_ACTIVATE=1

ENV PATH="/opt/conda/bin:$PATH"

# Install Flit
RUN python3 -m pip install flit;

# Install CleanSweep. The conda environment above already provides its dependencies.
RUN pip install --no-deps /tmp/cleansweep

# Check that CleanSweep and the external tools work
RUN cleansweep --version && \
    bcftools --version && \
    nucmer --version && \
    show-coords -h > /dev/null 2>&1 && \
    samtools --version && \
    (bwa 2>&1 | grep -q Version)
