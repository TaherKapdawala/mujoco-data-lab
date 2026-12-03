"""Fit a small supervised imitation baseline on recorded simulator data.
This evaluates action prediction on a held-out episode, not closed-loop success.
"""
from pathlib import Path
import json, numpy as np
root=Path(__file__).resolve().parent
files=sorted((root/'dataset').glob('episode_*.npz'))
if len(files)<2: raise RuntimeError('Collect at least two episodes first')
def read(path):
 d=np.load(path); stage=np.eye(8)[d['stage_id']]; start=np.broadcast_to(d['object_xyz'][0],(len(stage),3));q=d['robot_qpos'];
 return np.concatenate([np.ones((len(q),1)),q,start,stage],axis=1),d['action_target'],q
x=[];y=[]
for path in files[:-1]:
 X,Y,_=read(path);x.append(X);y.append(Y)
X=np.concatenate(x);Y=np.concatenate(y);test,target,q=read(files[-1]);ridge=.05
W=np.linalg.solve(X.T@X+ridge*np.eye(X.shape[1]),X.T@Y);pred=test@W
mae=np.mean(np.abs(pred-target),axis=0); hold=np.mean(np.abs(q-target),axis=0)
result={'model':'linear ridge imitation baseline','train_episodes':[p.name for p in files[:-1]],'test_episode':files[-1].name,'features':['joint positions','initial block position','oracle task stage'],'target':'current actuator position targets','metric':'mean absolute error in meters, by actuator','model_mae_m':mae.tolist(),'hold_current_position_mae_m':hold.tolist(),'test_samples':len(test),'limitations':['Offline held-out action prediction only; model was not rolled out in MuJoCo.','Oracle task stage and exact simulated positions are provided.','Only eight synthetic scripted demonstrations; no human data or VLA.','Nearby training samples and simple scripted trajectories make this a weak generalization test.']}
(root/'dataset/baseline-results.json').write_text(json.dumps(result,indent=2));np.savez_compressed(root/'dataset/linear-policy.npz',weights=W)
print(json.dumps(result,indent=2))
