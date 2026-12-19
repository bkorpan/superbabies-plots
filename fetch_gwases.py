"""
Download the GWAS summary statistics referenced by gwas_info/<trait>.csv into working_dir/GWASes/.

    python fetch_gwases.py                # all traits with a public source
    python fetch_gwases.py IQ cad stroke  # a subset
    python fetch_gwases.py --check        # only confirm each URL responds (fetches the first bytes)

Each file is saved under the exact `ss_file_name` in its gwas_info csv (decompressed where the
source is gzipped), which is what gwas.get_gwas reads. Existing files are skipped.
"""
import argparse
import csv
import gzip
import os
import sys
from dataclasses import dataclass
from typing import Optional

import requests

GWAS_DIR = "working_dir/GWASes"
GWAS_INFO_DIR = "gwas_info"

EBI = "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics"
# Public Nextcloud shares of the CTG lab (cncr.nl/research/summary_statistics); the share token is the
# WebDAV username. Downloading implies agreeing not to attempt to re-identify participants.
CTG_DAV = "https://vu.data.surf.nl/public.php/dav/files"


@dataclass
class Source:
    url: str
    gzipped: bool = False
    auth: Optional[tuple] = None
    citation: str = ""


SOURCES = {
    "IQ": Source(
        f"{CTG_DAV}/9tgwxmO5yosQkmb/SavageJansen_2018_intelligence_metaanalysis.txt",
        auth=("9tgwxmO5yosQkmb", ""),
        citation="Savage et al. 2018, Nat Genet 50:912 (CTG)",
    ),
    "depression": Source(
        f"{CTG_DAV}/MeRm4304NooUp26/sumstats_depressed_affect_ctg_format.txt.gz",
        gzipped=True,
        auth=("MeRm4304NooUp26", ""),
        citation="Nagel et al. 2018, Nat Genet 50:920, depressed-affect subcluster (CTG)",
    ),
    "alzheimer": Source(
        f"{EBI}/GCST90012001-GCST90013000/GCST90012877/GCST90012877_buildGRCh37.tsv.gz",
        gzipped=True,
        citation="Schwartzentruber et al. 2021 (GWAS Catalog GCST90012877)",
    ),
    "breast_cancer": Source(
        f"{EBI}/GCST004001-GCST005000/GCST004988/harmonised/29059683-GCST004988-EFO_0000305-build37.f.tsv.gz",
        gzipped=True,
        citation="Michailidou et al. 2017, harmonised (GWAS Catalog GCST004988)",
    ),
    "cad": Source(
        f"{EBI}/GCST90132001-GCST90133000/GCST90132314/GCST90132314_buildGRCh37.tsv",
        citation="Aragam et al. 2022 (GWAS Catalog GCST90132314)",
    ),
    "ckd": Source(
        "https://ckdgen.imbi.uni-freiburg.de/files/Wuttke2019/CKD_overall_ALL_JW_20180223_nstud30.dbgap.txt.gz",
        gzipped=True,
        citation="Wuttke et al. 2019 (CKDGen)",
    ),
    "colon_cancer": Source(
        f"{EBI}/GCST90428001-GCST90429000/GCST90428118/GCST90428118.tsv.gz",
        gzipped=True,
        citation="GWAS Catalog GCST90428118",
    ),
    "osteoarthritis": Source(
        f"{EBI}/GCST90134001-GCST90135000/GCST90134288/GCST90134288_buildGRCh37.csv",
        citation="Boer et al. 2021 (GWAS Catalog GCST90134288)",
    ),
    "parkinson": Source(
        f"{EBI}/GCST009001-GCST010000/GCST009325/GCST009325.tsv",
        citation="Nalls et al. 2019 (GWAS Catalog GCST009325)",
    ),
    "stroke": Source(
        f"{EBI}/GCST006001-GCST007000/GCST006906/MEGASTROKE.1.AS.EUR.out",
        citation="Malik et al. 2018, MEGASTROKE any-stroke EUR (GWAS Catalog GCST006906)",
    ),
    "t2d": Source(
        "https://cnsgenomics.com/data/t2d/Xue_et_al_T2D_META_Nat_Commun_2018.gz",
        gzipped=True,
        citation="Xue et al. 2018, Nat Commun (Yang lab)",
    ),
}

def read_ss_file_name(trait):
    with open(os.path.join(GWAS_INFO_DIR, f"{trait}.csv")) as f:
        for row in csv.reader(f, delimiter=" "):
            if row and row[0] == "ss_file_name":
                return row[1]
    raise KeyError(f"no ss_file_name in {GWAS_INFO_DIR}/{trait}.csv")


def download(source, dest):
    tmp = dest + ".part"
    # identity: some servers gzip text responses on the fly, which would defeat the size check below
    with requests.get(source.url, stream=True, auth=source.auth, timeout=60,
                      headers={"User-Agent": "Mozilla/5.0", "Accept-Encoding": "identity"}) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        raw = r.raw
        raw.decode_content = False
        stream = gzip.GzipFile(fileobj=raw) if source.gzipped else raw
        with open(tmp, "wb") as f:
            while True:
                chunk = stream.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done = raw.tell() if hasattr(raw, "tell") else done + len(chunk)
                if total:
                    print(f"\r  {done / 2**20:8.0f} / {total / 2**20:.0f} MB downloaded", end="", flush=True)
        print()
        if total and done < total:
            raise IOError(f"connection closed after {done} of {total} bytes")
    os.replace(tmp, dest)


def check(source):
    r = requests.get(source.url, stream=True, auth=source.auth, timeout=60,
                     headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-4095"})
    r.raise_for_status()
    r.raw.decode_content = False
    head = r.raw.read(4096)
    r.close()
    if source.gzipped:
        head = gzip.GzipFile(fileobj=__import__("io").BytesIO(head)).read(200) if head[:2] == b"\x1f\x8b" else b"<not gzip!>"
    first_line = head.split(b"\n", 1)[0][:120]
    ctype = r.headers.get("Content-Type", "")
    size = r.headers.get("Content-Range", r.headers.get("Content-Length", "?"))
    return f"{r.status_code} {ctype} {size}\n    header: {first_line.decode(errors='replace')}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traits", nargs="*", help="traits to fetch (default: all with a public source)")
    parser.add_argument("--check", action="store_true", help="only verify that each source URL responds")
    args = parser.parse_args()

    traits = args.traits or list(SOURCES)
    os.makedirs(GWAS_DIR, exist_ok=True)
    failures = []

    for trait in traits:
        if trait not in SOURCES:
            print(f"{trait}: no known source (known: {', '.join(SOURCES)})")
            failures.append(trait)
            continue

        source = SOURCES[trait]
        dest = os.path.join(GWAS_DIR, read_ss_file_name(trait))

        try:
            if args.check:
                print(f"{trait}: {check(source)}")
            elif os.path.exists(dest):
                print(f"{trait}: {dest} already present, skipping")
            else:
                print(f"{trait}: downloading {source.url}\n  -> {dest}  [{source.citation}]")
                download(source, dest)
        except Exception as e:
            print(f"{trait}: FAILED: {e}")
            failures.append(trait)

    if failures:
        print(f"\nFailed: {', '.join(failures)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
