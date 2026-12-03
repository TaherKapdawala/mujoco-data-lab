"""Collect synthetic scripted demonstrations from a MuJoCo physics simulation."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
import argparse,json,sys
from pathlib import Path
import cv2
import numpy as np
import mujoco

ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('--episodes',type=int,default=6);parser.add_argument('--seed',type=int,default=42);parser.add_argument('--render-every',type=int,default=25);parser.add_argument('--no-render',action='store_true');args=parser.parse_args()
model=mujoco.MjModel.from_xml_path(str(ROOT/'scene.xml')); data=mujoco.MjData(model);rng=np.random.default_rng(args.seed)
renderer=None
if not args.no_render:
    try: renderer=mujoco.Renderer(model,height=480,width=640)
    except Exception as e: print('Offscreen renderer unavailable:',e,file=sys.stderr);raise
out=ROOT/'dataset';out.mkdir(exist_ok=True)
block_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'block');block_jid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,'block_free');block_q=model.jnt_qposadr[block_jid];site_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,'tool');geomL=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'leftfinger');geomR=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'rightfinger');geomB=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'blockgeom'); robot_joints=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in ['x','y','z','fingerL','fingerR']]; qadr=[int(model.jnt_qposadr[j]) for j in robot_joints]; vadr=[int(model.jnt_dofadr[j]) for j in robot_joints]
summary=[]
for ep in range(args.episodes):
    mujoco.mj_resetData(model,data);x=float(rng.uniform(-.23,-.08));y=float(rng.uniform(-.14,.02));data.qpos[block_q:block_q+3]=[x,y,.026];data.ctrl[:]=[x,y,0,0,0];mujoco.mj_forward(model,data)
    # z is relative to the carriage at z=.30; finger pads center at .20+z.
    # Position targets are commanded by a scripted expert, not a learned model.
    phases=[('approach',[x,y,0,0,0],400),('descend',[x,y,-.135,0,0],300),('grasp',[x,y,-.135,.038,.038],400),('lift',[x,y,-.035,.038,.038],450),('transport',[.24,.13,-.035,.038,.038],650),('lower',[.24,.13,-.10,.038,.038],400),('release',[.24,.13,-.10,0,0],400),('retreat',[.24,.13,0,0,0],350)]
    times=[];qpos=[];qvel=[];actions=[];obj=[];tool=[];stage=[];contacts=[];frames=[];writer=None
    if renderer:
        writer=cv2.VideoWriter(str(out/f'episode_{ep:03d}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),20.0,(640,480))
        if not writer.isOpened():raise RuntimeError('Could not open mp4 writer')
    counter=0
    for k,(name,control,n) in enumerate(phases):
        start_ctrl=data.ctrl.copy(); target_ctrl=np.asarray(control)
        for step in range(n):
            alpha=min(1.0,(step+1)/(n*.8)); alpha=alpha*alpha*(3-2*alpha)
            data.ctrl[:]=start_ctrl+(target_ctrl-start_ctrl)*alpha
            mujoco.mj_step(model,data);counter+=1
            if counter%args.render_every==0:
                times.append(float(data.time));qpos.append(data.qpos[qadr].copy());qvel.append(data.qvel[vadr].copy());actions.append(data.ctrl.copy());obj.append(data.xpos[block_id].copy());tool.append(data.site_xpos[site_id].copy());stage.append(k)
                touch=[0,0]
                for ci in range(data.ncon):
                    c=data.contact[ci];pair={int(c.geom1),int(c.geom2)}
                    if geomB in pair and geomL in pair:touch[0]=1
                    if geomB in pair and geomR in pair:touch[1]=1
                contacts.append(touch)
                if renderer:
                    renderer.update_scene(data,camera='overview');frame=renderer.render();writer.write(cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
                    if ep==0 and (len(times)-1)%4==0:frames.append(frame.copy())
    if writer:writer.release()
    qpos=np.asarray(qpos);qvel=np.asarray(qvel);actions=np.asarray(actions);obj=np.asarray(obj);tool=np.asarray(tool);contacts=np.asarray(contacts);stage=np.asarray(stage);times=np.asarray(times)
    success=bool(.155<obj[-1,0]<.325 and .05<obj[-1,1]<.21 and obj[-1,2]<.065)
    lifted=bool(np.max(obj[:,2])>.08);both_contact=bool(np.any((contacts[:,0]>0)&(contacts[:,1]>0)))
    np.savez_compressed(out/f'episode_{ep:03d}.npz',time_s=times,robot_qpos=qpos,robot_qvel=qvel,action_target=actions,object_xyz=obj,tool_xyz=tool,stage_id=stage,finger_contacts=contacts)
    summary.append({'episode':ep,'block_start':[x,y,.026],'success':success,'lifted':lifted,'both_fingers_contact':both_contact,'samples':len(times),'video':f'episode_{ep:03d}.mp4' if renderer else None,'data':f'episode_{ep:03d}.npz','final_object_xyz':obj[-1].tolist()})
    print(f'episode {ep}: success={success} lifted={lifted} both_contacts={both_contact} final={obj[-1].round(3)}',flush=True)
    if ep==0 and frames:
        thumbnail=np.concatenate([frames[int(i)] for i in np.linspace(0,len(frames)-1,6)],axis=1);cv2.imwrite(str(ROOT/'episode-contact-sheet.jpg'),cv2.cvtColor(thumbnail,cv2.COLOR_RGB2BGR))
manifest={'name':'MuJoCo Cartesian pick-and-place demonstrations','mujoco_version':mujoco.__version__,'seed':args.seed,'task':'Pick up block and place in tray','demonstrator':'scripted expert, no human demonstrations','simulation_timestep_s':float(model.opt.timestep),'sample_period_s':float(model.opt.timestep*args.render_every),'stages':[p[0] for p in phases],'action_definition':'position actuator targets for x,y,z,fingerL,fingerR; finger axes and qpos measured in meters','data_channels':['time_s','robot_qpos','robot_qvel','action_target','object_xyz','tool_xyz','stage_id','finger_contacts'],'success_definition':'block center inside tray bounds and below 0.065m at episode end','caveats':['Synthetic scripted demonstrations; no real human or wearable data.','Cartesian gantry, not a six-axis articulated robot or humanoid.','MuJoCo exact simulated state and contact indicators are simulator ground truth, not real-world measurements.','Recorded observation/action samples are post-step states paired with current held actuator commands; video and sampled arrays share sampling times.','Contact is binary at sampling instants, not measured force.','This is an initial collection pipeline, not a trained VLA or established human-to-robot mapping.'],'episodes':summary}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2));print('Wrote',len(summary),'episodes to',out)
if renderer:renderer.close()
