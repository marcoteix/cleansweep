# Bioconda recipe

`meta.yaml` is the recipe that publishes CleanSweep on [Bioconda](https://bioconda.github.io).
Bioconda builds packages from the recipes in the
[bioconda-recipes](https://github.com/bioconda/bioconda-recipes) repository, so the recipe has to
be submitted there. This folder only keeps a copy.

## Submit the first release

1. Create the release on GitHub. The recipe downloads the source from the `v<version>` tag:

   ```bash
   git tag v1.0.0
   git push origin v1.0.0
   ```

2. Get the checksum of the release archive and put it in `meta.yaml` instead of `REPLACE_WITH_SHA256`:

   ```bash
   curl -sL https://github.com/marcoteix/cleansweep/archive/refs/tags/v1.0.0.tar.gz | shasum -a 256
   ```

3. Fork [bioconda-recipes](https://github.com/bioconda/bioconda-recipes) on GitHub, clone your fork
   and create a branch:

   ```bash
   git clone https://github.com/<your-username>/bioconda-recipes.git
   cd bioconda-recipes
   git switch -c add-cleansweep
   ```

4. Copy the recipe to `recipes/cleansweep/meta.yaml`.

5. Optional, but it catches most problems before review: lint and build the recipe locally.
   This needs `bioconda-utils` (`conda create -n bioconda -c conda-forge -c bioconda bioconda-utils`)
   and Docker:

   ```bash
   bioconda-utils lint recipes/ --packages cleansweep
   bioconda-utils build --docker --mulled-build-and-test --packages cleansweep
   ```

6. Commit, push and open a pull request to `bioconda/bioconda-recipes` titled **Add cleansweep**.
   Bioconda's CI lints the recipe and builds and tests the package.

7. When all checks pass, add this comment to the pull request to ask for a review:

   ```
   @BiocondaBot please add label
   ```

   A Bioconda member then reviews and merges it. The package can be installed shortly after:

   ```bash
   conda install -c conda-forge -c bioconda cleansweep
   ```

## Later releases

After the recipe is merged, a Bioconda bot watches the GitHub tags. When you push a new tag
(e.g. `v1.0.1`), it opens a pull request that updates the version and the checksum. Check it and,
if the dependencies changed in `pyproject.toml`, update `requirements: run` in that pull request.
Keep this copy of `meta.yaml` in sync.

## Notes on the recipe

- `run` lists the Python dependencies from `pyproject.toml` (with conda-forge names, e.g.
  `matplotlib-base`) and the external tools: bcftools, MUMmer 4, BWA and samtools.
- `run_exports` is required by Bioconda for every recipe.
- Pilon is not included: users install it themselves (`conda install -c bioconda pilon`).
