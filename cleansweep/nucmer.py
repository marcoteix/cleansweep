"""Building the CleanSweep reference with nucmer (``cleansweep prepare``)."""
from copy import deepcopy
from dataclasses import dataclass
import io
from pathlib import Path
import pandas as pd
from typing import Dict, List, Tuple, Union
from cleansweep.typing import File, Directory
from Bio import SeqIO
from Bio.Seq import Seq
import subprocess
import shutil
import joblib
import gzip
import logging

#: Column names of the tab-separated output of ``show-coords -l -q -T``.
NUCMER_COORDS_HEADER = [
    "ref_start",
    "ref_end",
    "query_start",
    "query_end",
    "ref_aln_len",
    "query_aln_len",
    "pct_identity",
    "ref_len",
    "query_len",
    "ref",
    "query"
]

#: Column names given to the tab-separated output of ``show-snps -T -r``.
#: Only ``pos`` (position in the target reference) is used by CleanSweep.
NUCMER_SNPS_HEADER = [
    "pos",
    "ref",
    "alt",
    "query_pos",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "ref_id",
    "query_id"
]

@dataclass
class NucmerAlignment:
    """Builds the reference used to align plate sweep reads.

    The reference contains the target strain genome and the parts of the
    background strain genomes that the target does not share. Shared parts are
    removed from the background genomes so that reads from shared regions align
    to the target only. Shared regions are found by aligning each background
    genome to the target genome with nucmer (MUMmer).

    Parameters
    ----------
    min_identity : float, optional
        Minimum identity (between 0 and 1) of an alignment for the region to
        count as shared. Defaults to 0.8.
    min_length : int, optional
        Minimum length (bp) of an alignment for the region to count as shared.
        Defaults to 150.

    Attributes
    ----------
    chrom : list of str
        Contig names of the target genome.
    gaps : pandas.DataFrame
        Regions of the first target contig not shared with any background
        genome (see :meth:`get_gaps`).
    snps : pandas.DataFrame
        Positions where the background genomes differ from the target genome,
        from ``show-snps``.
    """

    min_identity: float = .80
    min_length: int = 150

    def prepare(
        self,
        reference: File,
        queries: List[File],
        output: Directory,
        tmp_dir: Union[None, Directory] = None,
        keep_tmp: bool = True
    ):
        """Build the CleanSweep reference and the prepare file.

        Writes two files to ``output``:

        - ``cleansweep.reference.fa``: the target genome followed by the masked
          background genomes;
        - ``cleansweep.prepare.swp``: a joblib file with a dictionary holding the
          SNPs between references (``"snps"``), the regions unique to the target
          (``"gaps"``), and the target contig names (``"chrom"``). It is read by
          ``cleansweep filter``.

        Parameters
        ----------
        reference : File
            FASTA file of the target strain (optionally gzip-compressed).
        queries : list of File or None
            FASTA files of the background strains (optionally gzip-compressed).
            If None or empty, the reference is the target genome only and the
            whole first target contig is a gap.
        output : Directory
            Output folder. Created if it does not exist.
        tmp_dir : Directory or None, optional
            Folder for temporary files (nucmer outputs, uncompressed FASTA
            files). Defaults to ``<output>/tmp``.
        keep_tmp : bool, optional
            If False, deletes the temporary folder at the end. Defaults to True.
        """

        outdir = Path(output)
        outdir.mkdir(
            exist_ok = True
        )

        if tmp_dir is None:
            tmp_dir = outdir.joinpath("tmp")

        tmp_dir = Path(tmp_dir)
        tmp_dir.mkdir(
            exist_ok = True
        )

        # Write reference FASTA to output
        output_fasta = outdir.joinpath(
            "cleansweep.reference.fa"
        )

        # Unzip input files if needed
        reference, queries = self.__unzip_fastas(
            reference,
            queries,
            tmp_dir
        )

        with self.open_fasta(reference) as input_file, self.open_fasta(output_fasta, "w") as output_file:

            reference_fasta = SeqIO.parse(input_file, "fasta")

            # Write to output file
            SeqIO.write(
                reference_fasta,
                output_file,
                "fasta"
            )

        # Extract contig IDs
        with self.open_fasta(reference) as input_file:

            reference_fasta = SeqIO.parse(input_file, "fasta")

            self.chrom = [
                x.name
                for x in reference_fasta
            ]

        if (
            not queries is None and \
            len(queries)
        ):

            # Align queries to the reference with nucmer
            file_map = self.align(
                reference = reference,
                queries = queries,
                outdir = outdir,
                tmp_dir = tmp_dir
            )

            # For each query file, mask and write to output
            for record, files in file_map.items():

                coords = self.read_coords(files["coords"])
                with self.open_fasta(output_fasta, "a") as output_file:
                    self.mask(coords, files["fasta"], record, output_file)

            # Get a list of unaligned regions in the reference
            self.gaps = self.get_gaps(
                [x["coords"] for x in file_map.values()],
                contig = self.chrom[0]
            )

        else:

            # There is nothing to align nor more FASTAs to write to the reference
            # self.snps should be an empty DataFrame
            # self.gaps should span the first contig of the reference (the one
            # cleansweep filter evaluates)
            self.gaps = [(1, -1)]

            self.snps = pd.DataFrame(
                [],
                columns = NUCMER_SNPS_HEADER
            )

        self.gaps = pd.DataFrame(
            self.gaps,
            columns = [
                "start",
                "end"
            ]
        ).set_index("start")

        # Write gaps, snps, and contig names to output
        joblib.dump(
            {
                "snps": deepcopy(self.snps),
                "gaps": deepcopy(self.gaps),
                "chrom": deepcopy(self.chrom)
            },
            outdir.joinpath(
                "cleansweep.prepare.swp"
            ),
            compress = 3
        )

        if not keep_tmp:
            shutil.rmtree(tmp_dir)

    def align(
        self,
        reference: File,
        queries: List[File],
        outdir: Directory,
        tmp_dir: Directory
    ) -> Dict[str, Dict[str, str]]:
        """Align each background genome to the target genome with nucmer.

        For each background FASTA file, runs ``nucmer``, ``show-coords`` and
        ``show-snps``, and stores the SNPs in :attr:`snps`.

        Parameters
        ----------
        reference : File
            Uncompressed FASTA file of the target strain.
        queries : list of File
            Uncompressed FASTA files of the background strains.
        outdir : Directory
            Output folder. Created if it does not exist.
        tmp_dir : Directory
            Folder for the nucmer outputs. Created if it does not exist.

        Returns
        -------
        dict
            Maps each background contig name to a dictionary with the paths to
            the nucmer delta file (``"delta"``), the coordinates file
            (``"coords"``) and the FASTA file (``"fasta"``) of its genome.
        """

        outdir = Path(outdir)
        outdir.mkdir(exist_ok=True)
        tmp_dir = Path(tmp_dir)
        tmp_dir.mkdir(exist_ok=True)

        self.__coords = {}
        # Holds SNPs between references
        self.snps = []

        for n, q in enumerate(queries):

            delta_file = str(tmp_dir.joinpath(f"nucmer.{n}.delta"))
            coords_file = str(tmp_dir.joinpath(f"nucmer.{n}.coords"))

            # Align with nucmer
            self.nucmer(reference, q, delta_file)
            # Convert .delta file to .coords
            self.get_coords(delta_file, coords_file)
            # Get SNPs
            self.snps.append(
                self.get_snps(delta_file)
            )

            # Extract query ID and add to the map to coords files
            for record in SeqIO.parse(q, "fasta"):
                self.__coords[record.id] = {
                    "delta": delta_file,
                    "coords": coords_file,
                    "fasta": q
                }

        self.snps = pd.concat(self.snps) \
            .reset_index()

        return self.__coords

    def nucmer(self, reference: File, query: File, output: File):
        """Run nucmer to align one genome to the target genome.

        Parameters
        ----------
        reference : File
            Uncompressed FASTA file of the target strain.
        query : File
            Uncompressed FASTA file of a background strain.
        output : File
            Path of the delta file to create (must end in ``.delta``).

        Raises
        ------
        RuntimeError
            If nucmer fails.
        """

        command = [
            "nucmer",
            str(reference),
            str(query),
            "-p",
            str(output).removesuffix(".delta")
        ]

        rc = subprocess.run(command, stderr=subprocess.PIPE, text=True)

        if not rc.returncode == 0:
            raise RuntimeError(f"Command \"{' '.join(command)}\" failed with return code {rc.returncode}:\n{rc.stderr}")

    def get_coords(
        self,
        delta: File,
        output: File
    ):
        """Convert a nucmer delta file to a table of alignment coordinates.

        Runs ``show-coords -l -q -T``.

        Parameters
        ----------
        delta : File
            nucmer delta file.
        output : File
            Path of the coordinates file to create.

        Raises
        ------
        RuntimeError
            If show-coords fails.
        """

        command = [
            "show-coords",
            "-l",
            "-q",
            "-T",
            str(delta)
        ]

        with open(output, "w") as file:
            rc = subprocess.run(command, stdout=file, stderr=subprocess.PIPE, text=True)

        if not rc.returncode == 0:
            raise RuntimeError(f"Command \"{' '.join(command)}\" failed with return code {rc.returncode}:\n{rc.stderr}")

    def read_coords(self, file: File) -> pd.DataFrame:
        """Read a coordinates file written by :meth:`get_coords`.

        Parameters
        ----------
        file : File
            Coordinates file.

        Returns
        -------
        pandas.DataFrame
            One row per alignment, with the columns in
            :data:`NUCMER_COORDS_HEADER`. Coordinates are 1-based and inclusive;
            ``start`` is greater than ``end`` for reverse-strand alignments.
        """

        self.coords = pd.read_csv(
            file,
            sep = "\t",
            skiprows = 4,
            names = NUCMER_COORDS_HEADER
        )

        # Extract the name of the query sequence
        self.query = self.coords["query"]

        return self.coords

    def get_mask_limits(
        self,
        coords: pd.DataFrame,
        invert: bool = False
    ) -> List[Tuple[int, int]]:
        """Find the regions of one sequence that are not covered by alignments.

        Only alignments with at least ``min_identity`` identity and
        ``min_length`` length are used. All rows of ``coords`` must refer to the
        same sequence.

        Parameters
        ----------
        coords : pandas.DataFrame
            Alignments, as returned by :meth:`read_coords`.
        invert : bool, optional
            If False, finds the unaligned regions of the background (query)
            sequence; if True, of the target (reference) sequence. Defaults to
            False.

        Returns
        -------
        list of tuple of int
            Unaligned regions as ``(start, end)`` pairs, 1-based and inclusive,
            sorted by position. ``end`` is -1 for a region that runs to the end
            of the sequence (used when the sequence length is unknown because no
            alignment was given). Empty if the whole sequence is aligned.
        """

        if invert:
            subject = "ref"
        else:
            subject = "query"

        # Sequence length, if known
        length = int(coords[f"{subject}_len"].iloc[0]) if len(coords) else None

        # Exclude regions with < min_identity
        pass_coords = coords[
           coords.pct_identity.ge(
                self.min_identity * 100
            )
        ]

        # Exclude regions with < min_length
        pass_coords = pass_coords[
            pass_coords[["ref_aln_len", "query_aln_len"]] \
                .max(axis=1).ge(self.min_length)
        ]

        # Place alignments in the same orientation (start <= end)
        starts = pass_coords[[f"{subject}_start", f"{subject}_end"]].min(axis=1)
        ends = pass_coords[[f"{subject}_start", f"{subject}_end"]].max(axis=1)

        # Walk along the sequence in order of alignment start. Positions between
        # the cursor and the next alignment start are not covered by any
        # alignment. Overlapping and nested alignments are handled by only ever
        # moving the cursor forward.
        unaligned = []
        cursor = 1

        for start, end in sorted(zip(starts.astype(int), ends.astype(int))):

            if start > cursor:
                unaligned.append((cursor, start - 1))

            cursor = max(cursor, end + 1)

        # The region after the last alignment
        if length is None:
            unaligned.append((cursor, -1))
        elif cursor <= length:
            unaligned.append((cursor, length))

        return unaligned

    def mask(
        self,
        coords: pd.DataFrame,
        fasta: File,
        query_id: str,
        output: File
    ):
        """Write one background contig without the regions it shares with the target.

        The unaligned pieces of the contig are joined together. A contig that
        is fully shared with the target is not written.

        Parameters
        ----------
        coords : pandas.DataFrame
            Alignments of the background genome, as returned by
            :meth:`read_coords`. Only rows of contig ``query_id`` are used.
        fasta : File
            FASTA file of the background genome.
        query_id : str
            Name of the contig to write.
        output : File or file object
            Where the masked contig is written (FASTA format).

        Raises
        ------
        RuntimeError
            If ``fasta`` has no contig named ``query_id``.
        """

        # Only use the alignments of this contig
        self.masks = self.get_mask_limits(
            coords = coords[coords["query"].astype(str).eq(str(query_id))]
        )

        found_record = False

        for record in SeqIO.parse(fasta, "fasta"):

            if record.id == query_id:
                masked_record = record

                masked_record.seq = Seq(self.mask_string(str(record.seq), self.masks))

                if len(masked_record.seq):
                    SeqIO.write(masked_record, output, "fasta")
                else:
                    logging.info(
                        f"Contig {query_id} is fully shared with the target. Not adding it to the reference."
                    )

                found_record = True
                break

        if not found_record:
            raise RuntimeError(f"Found no record in the FASTA file {str(fasta)} with ID {query_id}.")

    def mask_string(self, s: str, masks: List[Tuple[int, int]]) -> str:
        """Keep only some regions of a sequence.

        Parameters
        ----------
        s : str
            Sequence.
        masks : list of tuple of int
            Regions to keep, as 1-based, inclusive ``(start, end)`` pairs, as
            returned by :meth:`get_mask_limits`. An ``end`` of -1 means "until the
            end of the sequence".

        Returns
        -------
        str
            The kept regions joined together, in the order given.
        """

        masked_s = []
        for start, end in masks:
            masked_s.append(
                s[start - 1:end] if end > -1 else s[start - 1:]
            )

        return "".join(masked_s)

    def get_snps(
        self,
        delta: File
    ) -> pd.DataFrame:
        """List the SNPs between the target and a background genome.

        Runs ``show-snps -T -r`` on a nucmer delta file.

        Parameters
        ----------
        delta : File
            nucmer delta file.

        Returns
        -------
        pandas.DataFrame
            One row per SNP, with the columns in :data:`NUCMER_SNPS_HEADER`.

        Raises
        ------
        RuntimeError
            If show-snps fails.
        """

        cmd = [
            "show-snps",
            "-T",
            "-r",
            str(delta)
        ]

        rc = subprocess.run(
            cmd,
            capture_output = True,
            text = True
        )

        if rc.returncode:
            raise RuntimeError(
                f"Command \"{' '.join(cmd)}\" failed with return code {rc.returncode}:\n{rc.stderr}"
            )

        return pd.read_table(
            io.StringIO(
                rc.stdout
            ),
            skiprows = 4,
            names = NUCMER_SNPS_HEADER
        )

    def get_gaps(
        self,
        coords: List[File],
        contig: str
    ) -> List[Tuple[int, int]]:
        """Find the regions of a target contig not shared with any background genome.

        Parameters
        ----------
        coords : list of File
            Coordinates files of all background genomes (see :meth:`get_coords`).
        contig : str
            Name of the target contig.

        Returns
        -------
        list of tuple of int
            Unaligned regions of ``contig``, as returned by
            :meth:`get_mask_limits`.
        """

        # Concatenate the coords files from all queries
        coord = pd.concat(
            [
                self.read_coords(file)
                for file in coords
            ]
        )

        # Only use the alignments to this contig
        return self.get_mask_limits(
            coords = coord[coord["ref"].astype(str).eq(str(contig))],
            invert = True
        )

    def open_fasta(
        self,
        file: File,
        mode: str = "r"
    ):
        """Open a FASTA file, decompressing it if its name ends in ``.gz``.

        Parameters
        ----------
        file : File
            Path to the FASTA file.
        mode : str, optional
            ``"r"``, ``"w"`` or ``"a"``. Files are opened in text mode. Defaults
            to ``"r"``.

        Returns
        -------
        file object
            The open file.
        """

        if str(file).endswith(".gz"):

            return gzip.open(file, mode = mode+"t")

        else:

            return open(file, mode = mode)

    def __unzip_fastas(
        self,
        reference: File,
        queries: Union[None, List[File]],
        tmp_dir: Directory
    ) -> Tuple[File, List[File]]:
        """Decompress gzip-compressed FASTA files into the temporary folder.

        nucmer cannot read compressed files, so compressed inputs (names ending
        in ``.gz``) are written uncompressed to ``tmp_dir``.

        Parameters
        ----------
        reference : File
            FASTA file of the target strain.
        queries : list of File or None
            FASTA files of the background strains.
        tmp_dir : Directory
            Folder for the uncompressed files.

        Returns
        -------
        tuple
            The paths to use for the target and background FASTA files
            (unchanged for files that were not compressed).
        """

        unzip_reference = deepcopy(reference)
        unzip_queries = deepcopy(queries)

        # Check if reference is .gz
        if str(reference).endswith(".gz"):

            unzip_reference = tmp_dir.joinpath(
                str(Path(unzip_reference).name).removesuffix(".gz")
            )

            with self.open_fasta(reference) as infile, self.open_fasta(unzip_reference, "w") as outfile:

                fasta = SeqIO.parse(infile, "fasta")

                # Write to output file, uncompressed
                SeqIO.write(fasta, outfile, "fasta")

        if not queries is None:
            for n, query in enumerate(queries):

                if str(query).endswith(".gz"):

                    unzip_queries[n] = tmp_dir.joinpath(
                        str(Path(query).name).removesuffix(".gz")
                    )

                    with self.open_fasta(query) as infile, self.open_fasta(unzip_queries[n], "w") as outfile:

                        fasta = SeqIO.parse(infile, "fasta")

                        # Write to output file, uncompressed
                        SeqIO.write(fasta, outfile, "fasta")

        return unzip_reference, unzip_queries
