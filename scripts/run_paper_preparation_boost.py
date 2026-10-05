"""Two additional free GPUs consume the unstarted queue from its tail once."""
from pathlib import Path
import sys,argparse,json
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
import prepare_paper_ttt as prep
p=argparse.ArgumentParser();p.add_argument('--rank',type=int,required=True);x=p.parse_args();original=prep.gate;plan=original();assigned=set(json.loads((prep.OUT/'boost_assignments.json').read_text())['job_ids']);jobs=[j for j in reversed(plan['jobs']) if j['id'] in assigned]
# Job seeds and masks are unchanged; locks in worker prevent any recomputation
# when the original six workers later reach a completed tail condition.
prep.gate=lambda:dict(original(),jobs=jobs);prep.worker(x.rank,2)
