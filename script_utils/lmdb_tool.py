import sys
import pickle

import click
import foldcomp
import lmdb
from tqdm import tqdm

from proxyz.data.utils import lines, opener
from proxyz.utils import dict2object

@click.command(context_settings={"show_default": True})
@click.option(
    "--output_dir", type=str, default=None, required=True, help="output dir.",
)
@click.option(
    "--foldcomp_lookup_file",
    type=str,
    default="-",
    help="`sorted` foldcomp lookup file.",
)
@click.option("-v", "--verbose", is_flag=True, help="verbose output.")
def main(**args):
    args = dict2object(**args)

    with lmdb.open(args.output_dir, map_size=1<<36) as env:
        with env.begin(write=True) as txn:
            def items(f):
                prev_idx = -1
                for line in lines(f):
                    db_idx, db_key, _ = line.split("\t")
                    db_idx = int(db_idx)
                    assert db_idx > prev_idx, line
                    yield db_idx, db_key
                    prev_idx = db_idx

            with opener(args.foldcomp_lookup_file) as f:
                for idx, (_, pid) in tqdm(enumerate(items(f))):
                    txn.put(pickle.dumps(pid), pickle.dumps(idx))


if __name__ == "__main__":
    main()
