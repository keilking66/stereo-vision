"""Independent feature-based alignment check; not a calibration or distance acceptance test."""
from pathlib import Path
import sys,json
import cv2 as cv,numpy as np
import depth
out=Path(sys.argv[1])
params=Path('calibration_runs/run_qv_duiw4/camera_parameters')
maps,masks,q,axis,sign,baseline=depth.prepare_rectification(params,(1280,720))
sift=cv.SIFT_create(nfeatures=4000,contrastThreshold=0.015)
bf=cv.BFMatcher(cv.NORM_L2)
results=[]
for label,folder,index in [('old_pair0',Path('calibration_runs/run_qv_duiw4/frames_pair'),0)]+[(f'current_pair{i}',out,i) for i in (0,30,59)]:
 imgs=[cv.imread(str(folder/f'camera{j}_{index}.png')) for j in range(2)]
 rect=depth.apply_rectification(imgs,maps)
 gray=[cv.cvtColor(img,cv.COLOR_BGR2GRAY) for img in rect]
 keypoints,descriptors=zip(*(sift.detectAndCompute(img,None) for img in gray))
 item={'sample':label,'features':[len(k) for k in keypoints]}
 if any(d is None for d in descriptors):
  item['error']='insufficient features';results.append(item);continue
 forward=bf.knnMatch(descriptors[0],descriptors[1],k=2)
 reverse=bf.knnMatch(descriptors[1],descriptors[0],k=2)
 good_reverse={(m.queryIdx,m.trainIdx) for pair in reverse if len(pair)==2 for m,n in [pair] if m.distance<.7*n.distance}
 matches=[m for pair in forward if len(pair)==2 for m,n in [pair] if m.distance<.7*n.distance and (m.trainIdx,m.queryIdx) in good_reverse]
 item['mutual_ratio_matches']=len(matches)
 if len(matches)<12:
  item['error']='too few mutual matches';results.append(item);continue
 xy=[np.float32([keypoints[j][m.queryIdx if j==0 else m.trainIdx].pt for m in matches]) for j in (0,1)]
 cv.setRNGSeed(42)
 F,inliers=cv.findFundamentalMat(*xy,cv.FM_RANSAC,1.5,.999)
 if inliers is None:
  item['error']='fundamental matrix failed';results.append(item);continue
 inliers=inliers.ravel().astype(bool)
 delta=xy[0][inliers]-xy[1][inliers]
 item.update({'geometric_inliers':int(inliers.sum()),'median_signed_dx_px':float(np.median(delta[:,0])),
 'median_signed_dy_px':float(np.median(delta[:,1])),
 'median_abs_dy_px':float(np.median(np.abs(delta[:,1]))),'p95_abs_dy_px':float(np.percentile(np.abs(delta[:,1]),95)),
 'mean_gray':[float(np.mean(x)) for x in gray]})
 results.append(item)
 selected=np.flatnonzero(inliers)
 selected=selected[np.linspace(0,len(selected)-1,min(35,len(selected))).astype(int)]
 canvas=np.hstack(rect)
 rng=np.random.default_rng(9)
 for k in selected:
  a=np.rint(xy[0][k]).astype(int);b=np.rint(xy[1][k]).astype(int)+[1280,0]
  color=tuple(int(x) for x in rng.integers(80,256,3))
  cv.line(canvas,tuple(a),tuple(b),color,1,cv.LINE_AA)
  cv.circle(canvas,tuple(a),4,color,1);cv.circle(canvas,tuple(b),4,color,1)
 cv.imwrite(str(out/f'{label}_feature_matches.jpg'),cv.resize(canvas,(1280,360)))
report={'method':'SIFT mutual ratio 0.7 + unconstrained fundamental matrix RANSAC 1.5 px, rectified 1280x720. No vertical alignment prefilter.',
'limitation':'Natural feature correspondence check only. Current samples may contain motion. Not calibration board validation or metric distance ground truth.',
'results':results}
(out/'alignment_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
