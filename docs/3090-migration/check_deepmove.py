import sys
from pathlib import Path
from eval_harness.suite import Suite
from harness.schemas import TaskSpec,RunConfig
from harness.orchestrator import HarnessOrchestrator
from harness.profile import load_profile
from harness.llm_provider import OfflineProvider
import os
suite=Suite.model_validate_json(Path("eval_harness/foursquare_nyc_joint76_diagnosis.json").read_text())
case=suite.cases[0]
profile,model=load_profile(suite.task,suite.dataset,suite.model,mode="baseline")
task=TaskSpec(task=suite.task,dataset=suite.dataset,city=suite.city,model=suite.model,mode="baseline",metric_name=suite.metric_name,higher_is_better=True)
root=Path(os.environ["WORK"])
cfg=RunConfig(python=Path(sys.executable),formatted_input=root/"data/dataset/input_format/target/target_foursquare_NewYork.csv",runs_dir=root/"checks",fixed_partition=case.partition,epochs=1,seed=case.seed,gpu_id=0,save_weights=True)
print(HarnessOrchestrator(task,cfg,profile,model,OfflineProvider(profile,model)).run())
