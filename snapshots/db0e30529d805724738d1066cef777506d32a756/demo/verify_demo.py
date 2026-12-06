from pathlib import Path
import sys,json,re,base64,io,subprocess,concurrent.futures
import numpy as np
from PIL import Image
project=Path(__file__).resolve().parents[1];sys.path.insert(0,str(project/'demo'))
import erp_pipeline as erp
out=project/'demo/verification';out.mkdir(exist_ok=True)
g=erp.ErpGrid(96,54,0.009,47.5,26.5,.03,-.02)
v,u=np.indices((g.height,g.width)); rays=erp.rays_from_angles(*g.angles(u,v)); truth_range=20+((u+v*3)%90)*8
truth=rays*truth_range[...,None]
errs=[]
for bx in (-3.795169984,3.795169984):
 b1,_=erp.angles_from_rays(truth-np.array([bx,0,0]))
 beta,_=g.angles(u,v);disp=(beta-b1)/g.step
 got,r=erp.disparity_to_points(disp,g,bx)
 err=float(np.max(np.abs(got-truth)));assert err<1e-8,err;errs.append(err)
print('Synthetic geometry max XYZ error (cm):',errs,flush=True)
html=(project/'demo/stereo_erp_demo.html').read_text()
data=json.loads(re.search(r'<script id="demo-data" type="application/json">(.*?)</script>',html,re.S).group(1))
M=data['match_grid'];G=data['grid'];C=data['stereo']['camera1_x_cm'];expected=[]
for pair in data['pairs']:
 dot=pair['dots_erp'][0][len(pair['dots_erp'][0])//2+3]
 ui=int(np.floor((dot[0]+.5)*M['width']/G['width']-.5+.5));vi=int(np.floor((dot[1]+.5)*M['height']/G['height']-.5+.5))
 image=np.array(Image.open(io.BytesIO(base64.b64decode(pair['disparity'].split(',',1)[1]))))
 px=image[vi,ui];d=np.sign(C)*(int(px[0])*256+int(px[1]))/data['disparity_scale']
 beta0=(ui-M['cu'])*M['step']+M['beta_c'];alpha=(vi-M['cv'])*M['step']+M['alpha_c'];beta1=beta0-d*M['step']
 r0=erp.rays_from_angles(beta0,alpha);r1=erp.rays_from_angles(beta1,alpha)
 solution=np.linalg.lstsq(np.column_stack([r0,-r1]),np.array([C,0,0]),rcond=None)[0]
 expected.append({'pair':pair['id'],'u':ui,'v':vi,'range_m':float(solution[0]/100),'valid':bool(px[2]>200)})
js=r'''
(async()=>{
 const errors=[];const passed=[];
 window.addEventListener('error',e=>errors.push(e.message));
 window.addEventListener('unhandledrejection',e=>errors.push(String(e.reason)));
 const check=(x,msg)=>{if(!x)throw Error(msg);passed.push(msg)};
 const wait=async(test)=>{for(let i=0;i<100;i++){if(test())return;await new Promise(r=>setTimeout(r,20));}throw Error('Timed out waiting for page')};
 const pause=()=>new Promise(r=>setTimeout(r,100));
 try {
  const expected=EXPECTED;
  await wait(()=>document.querySelector('#calc dd.key'));
  const buttons=[...document.querySelectorAll('#pairs button')];check(buttons.length===4,'four photo pairs');
  for(let i=0;i<buttons.length;i++){
   buttons[i].click();await pause();await wait(()=>document.getElementById('calc').textContent.includes('列 u = '+expected[i].u));
   const text=document.getElementById('calc').innerText;
   if(expected[i].valid){
    const key=document.querySelector('#calc dd.key').textContent;
    const got=Number(key.match(/[\d.]+/)[0]);
    check(Math.abs(got-expected[i].range_m)<.006,'pair '+expected[i].pair+' range agrees with independent ray intersection');
   }else check(!document.querySelector('#calc dd.key') && text.includes('没有通过'),'invalid match has no fabricated depth');
   check(!/NaN|Infinity/.test(text),'pair '+expected[i].pair+' finite readout');
   check(document.querySelectorAll('img').length>0 && [...document.querySelectorAll('img')].every(im=>im.complete&&im.naturalWidth>0),'pair '+expected[i].pair+' images decoded');
  }
  document.getElementById('mode-raw').click();await pause();check(document.getElementById('mode-raw').getAttribute('aria-pressed')==='true','raw view toggle');
  document.getElementById('mode-erp').click();await pause();check(document.getElementById('mode-erp').getAttribute('aria-pressed')==='true','ERP view toggle');
  const erpc=document.getElementById('e-ov0'),rect=erpc.getBoundingClientRect();
  erpc.dispatchEvent(new PointerEvent('pointermove',{clientX:rect.x+rect.width*.45,clientY:rect.y+rect.height*.55,bubbles:true}));await pause();
  check(!/NaN|Infinity/.test(document.getElementById('erp-readout').innerText),'ERP pointer finite angles');
  document.getElementById('map-disp').click();await pause();check(document.getElementById('legend-lo').textContent.includes('视差'),'disparity display');
  document.getElementById('map-depth').click();await pause();check(document.getElementById('legend-lo').textContent.includes('距离'),'range display');
  const far=document.getElementById('far');far.value='6';far.dispatchEvent(new Event('input',{bubbles:true}));await pause();check(document.getElementById('far-value').textContent==='6.0 m','range slider');
  for(const mode of ['front','top','side']) {document.getElementById('view-'+mode).click();await pause();check(document.getElementById('view-'+mode).getAttribute('aria-pressed')==='true','point cloud '+mode);}
  for(const i of [0,3,1,2,0])buttons[i].click();await pause();await pause();check(document.getElementById('pipeline').textContent.includes('第 0 对'),'rapid switching settles on requested pair');
  const finalRange=Number(document.querySelector('#calc dd.key').textContent.match(/[\d.]+/)[0]);check(Math.abs(finalRange-expected[0].range_m)<.006,'rapid switch readout stays consistent');
  check(document.documentElement.scrollWidth<=window.innerWidth+2,'no page horizontal overflow');
  check(!errors.length,'no runtime errors');
  far.value='3';far.dispatchEvent(new Event('input',{bubbles:true}));
 } catch(e){errors.push(String(e));}
 const el=document.createElement('pre');el.id='verification-result';el.textContent=JSON.stringify({passed,errors,viewport:[innerWidth,innerHeight]});document.body.appendChild(el);
})();
'''.replace('EXPECTED',json.dumps(expected))
base=Path('/tmp/stereo-demo-browser-check');base.mkdir(exist_ok=True)
check_html=html.replace('</body>', '<script>'+js+'</script></body>')
(base/'check.html').write_text(check_html)
reports=[]
def run(spec):
 name,w,h,dark=spec
 cmd=['google-chrome','--headless=new','--no-sandbox','--disable-gpu','--hide-scrollbars','--disable-dev-shm-usage','--no-first-run','--user-data-dir='+str(base/('profile-'+name)),'--window-size='+str(w)+','+str(h),'--virtual-time-budget=12000','--dump-dom',str((base/'check.html').as_uri())]
 if dark:cmd.insert(-1,'--force-dark-mode')
 p=subprocess.run(cmd,capture_output=True,text=True,timeout=45)
 m=re.search(r'<pre id="verification-result">(.*?)</pre>',p.stdout,re.S)
 if not m:raise RuntimeError(name+': no result '+p.stderr[-700:])
 import html as htm
 result=json.loads(htm.unescape(m.group(1)));result['profile']=name
 (out/f'browser_{name}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 print(name,json.dumps(result,ensure_ascii=False),flush=True)
 return result
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
 reports=list(pool.map(run,[('desktop',1280,900,False),('narrow',500,900,False),('dark',1280,900,True)]))
report={'synthetic_geometry_max_abs_cm':errs,'reference_method':'independent least squares intersection of camera rays','probe_expectations':expected,'browser_tests':reports,'limit':'Geometry and UI checked; fitted historical images are not independent metric accuracy validation.'}
(out/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
assert all(not r['errors'] for r in reports)
