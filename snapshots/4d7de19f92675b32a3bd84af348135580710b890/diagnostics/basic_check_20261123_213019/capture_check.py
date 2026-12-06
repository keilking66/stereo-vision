
import sys,json,time
from pathlib import Path
import cv2 as cv,numpy as np,yaml
import calib,depth
out=Path(sys.argv[1]); config=Path('calibration_settings.yaml')
(out/'calibration_settings.yaml').write_text(config.read_text(),encoding='utf-8')
calib.parse_calibration_settings_file(config)
size=(1280,720)
maps,masks,q,axis,sign,baseline=depth.prepare_rectification(Path('calibration_runs/run_qv_duiw4/camera_parameters'),size)
rows=[]; start=time.monotonic()
try:
 with calib.open_stereo_capture() as cameras:
  for i in range(60):
   frames,dt=cameras.read()
   rows.append({'frame_index':i,'elapsed_s':time.monotonic()-start,'driver_pair_delta_ms':dt})
   if i in (0,30,59):
    for j,frame in enumerate(frames):
     if not cv.imwrite(str(out/f'camera{j}_{i}.png'),frame):raise RuntimeError('save failed')
    if i==30:
     rect=depth.apply_rectification(frames,maps)
     guide=[x.copy() for x in rect]
     for img in guide:
      for y in range(60,size[1],80):cv.line(img,(0,y),(size[0]-1,y),(0,255,0),1)
     for name,views in [('raw_pair',frames),('rectified_pair',guide)]:
      cv.imwrite(str(out/f'{name}.jpg'),cv.resize(np.hstack(views),(1280,360)))
  discarded=cameras.discarded
 stats={'captured_pairs':len(rows),'driver_delta_ms_median':float(np.median([x['driver_pair_delta_ms'] for x in rows])),
 'driver_delta_ms_max':float(max(x['driver_pair_delta_ms'] for x in rows)),
 'pair_fps_including_save_work':(len(rows)-1)/(rows[-1]['elapsed_s']-rows[0]['elapsed_s']),
 'discarded':discarded,'baseline_cm':baseline,'disparity_axis':axis,'disparity_sign':sign,
 'rows':rows,'status':'complete'}
except Exception as e:
 stats={'status':'failed','error':str(e),'captured_pairs':len(rows),'rows':rows}
 raise
finally:
 (out/'capture_report.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({k:v for k,v in stats.items() if k!='rows'},ensure_ascii=False,indent=2),flush=True)
