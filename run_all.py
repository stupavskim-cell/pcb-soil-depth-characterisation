"""Run numeric verification on an authorised local source workbook."""
from pathlib import Path
import sys,os,subprocess,argparse
p=argparse.ArgumentParser()
p.add_argument("workbook",type=Path);p.add_argument("--output",type=Path,default=Path("run"));args=p.parse_args()
work=args.output.resolve();work.mkdir(parents=True,exist_ok=True)
env=os.environ.copy();env["PCB_INPUT"]=str(args.workbook.resolve());env["PCB_WORKDIR"]=str(work);env["MPLBACKEND"]="Agg";env["SOURCE_DATE_EPOCH"]="1798329600"
root=Path(__file__).resolve().parent/"src"
names=["pcb_final_package.py","pcb_phase1.py","pcb_phase4.py","pcb_phase6_eiv.py","pcb_h4_full_audit.py","pcb_decision_audit.py","pcb_phase7_sampling_efficiency.py","pcb_three_final_tasks.py","pcb_bayesian_fold_audit.py"]
for name in names:
 cmd=[sys.executable,str(root/name)]+([str(args.workbook.resolve())] if name=="pcb_bayesian_fold_audit.py" else [])
 with (work/(name+".log")).open("w") as log:
  result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
 print(f"{name}: exit {result.returncode}",flush=True)
 if result.returncode:raise SystemExit(result.returncode)
for name,argv in [
 ("pcb_reviewer_baseline_audit.py",[str(work/"PCB_paired_zone_results.csv")]),
 ("pcb_endpoint_and_pairing_sensitivity.py",[str(args.workbook.resolve()),str(work/"endpoint_pairing_results.json")]),
 ("pcb_publication_figures.py",["--output",str(work/"figures")]),
 ("pcb_particle_size.py",[]),
 ("pcb_figure4.py",[str(work/"PCB_paired_zone_results.csv"),"--output",str(work/"figures")])]:
 with (work/(name+".log")).open("w") as log:
  result=subprocess.run([sys.executable,str(root/name),*argv],env=env,stdout=log,stderr=subprocess.STDOUT)
 print(f"{name}: exit {result.returncode}",flush=True)
 if result.returncode:raise SystemExit(result.returncode)
