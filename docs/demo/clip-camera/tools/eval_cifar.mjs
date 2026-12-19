// Zero-shot CIFAR accuracy of the in-browser CLIP. Usage: [ENS=1] node eval_cifar.mjs c10|c100 <vision dtype> <text dtype> <N>
// Expects c10.u8/c10.json (first N test images, HWC uint8, labels), c100.u8/c100.json/c100_names.json in the cwd.
import { AutoTokenizer, CLIPTextModelWithProjection, AutoProcessor, CLIPVisionModelWithProjection, RawImage, env } from '@huggingface/transformers';
import fs from 'fs';
const [,, dset, dtypeV='q8', dtypeT='q8', N='1000'] = process.argv;
const M='Xenova/clip-vit-base-patch32';
const tok=await AutoTokenizer.from_pretrained(M);
const tm=await CLIPTextModelWithProjection.from_pretrained(M,{dtype:dtypeT});
const proc=await AutoProcessor.from_pretrained(M);
const vm=await CLIPVisionModelWithProjection.from_pretrained(M,{dtype:dtypeV});
const names = dset==='c10' ? ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']
  : JSON.parse(fs.readFileSync('c100_names.json')).map(s=>s.replace(/_/g,' '));
const ys=JSON.parse(fs.readFileSync(dset+'.json')); const X=fs.readFileSync(dset+'.u8');
const norm=(a,d)=>{const n=a.length/d;for(let i=0;i<n;i++){let s=0;for(let j=0;j<d;j++)s+=a[i*d+j]**2;s=Math.sqrt(s);for(let j=0;j<d;j++)a[i*d+j]/=s}return a};
const TPL = process.env.ENS ? ['a photo of a {}.','a blurry photo of a {}.','a photo of the large {}.','a photo of the small {}.','a close-up photo of a {}.','a bright photo of a {}.','itap of a {}.','a good photo of a {}.'] : ['a photo of a {}.'];
const T=new Float32Array(names.length*512);
for(const t of TPL){const e=norm(Float32Array.from((await tm(tok(names.map(n=>t.replace('{}',n)),{padding:true,truncation:true}))).text_embeds.data),512);for(let i=0;i<e.length;i++)T[i]+=e[i];}
norm(T,512);
let ok=0,t0=performance.now(); const n=+N;
for(let i=0;i<n;i++){
  const img=new RawImage(new Uint8ClampedArray(X.subarray(i*3072,(i+1)*3072)),32,32,3);
  const v=norm(Float32Array.from((await vm(await proc(img))).image_embeds.data),512);
  let best=-1,bi=0;for(let c=0;c<names.length;c++){let s=0;for(let j=0;j<512;j++)s+=v[j]*T[c*512+j];if(s>best){best=s;bi=c}}
  ok+=bi===ys[i];
}
const ms=(performance.now()-t0)/n;
console.log(JSON.stringify({ens:!!process.env.ENS,dset,dtypeV,dtypeT,n,acc:ok/n,ms_per_image:+ms.toFixed(1)}));
