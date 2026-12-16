'use strict';

const runtimeUrl='https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21';
const modelsUrl='https://storage.googleapis.com/mediapipe-models';
const faceModel=modelsUrl+'/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const hairModel=modelsUrl+'/image_segmenter/hair_segmenter/float32/1/hair_segmenter.tflite';
const grid=96;
const clamp=(value,low,high)=>Math.max(low,Math.min(high,value));
let engines;

async function getEngines(){
  if(!engines){
    engines=(async()=>{
      const {FilesetResolver,FaceLandmarker,ImageSegmenter}=await import(runtimeUrl+'/vision_bundle.mjs');
      const runtime=await FilesetResolver.forVisionTasks(runtimeUrl+'/wasm');
      const face=await FaceLandmarker.createFromOptions(runtime,{
        baseOptions:{modelAssetPath:faceModel,delegate:'CPU'},
        runningMode:'IMAGE',numFaces:1
      });
      try{
        const hair=await ImageSegmenter.createFromOptions(runtime,{
          baseOptions:{modelAssetPath:hairModel,delegate:'CPU'},
          runningMode:'IMAGE',outputCategoryMask:true,outputConfidenceMasks:false
        });
        return {face,hair};
      }catch(error){
        face.close();
        throw error;
      }
    })().catch(error=>{engines=null;throw error});
  }
  return engines;
}

function canvasOf(width,height){
  const canvas=document.createElement('canvas');
  canvas.width=width;
  canvas.height=height;
  return canvas;
}

// 96칸 머리 마스크의 경계를 Marching Squares로 따라가서 작은 잡음과 내부 조각을 거른다.
function hairContours(mask){
  const segments=[[],[[3,2]],[[2,1]],[[3,1]],[[0,1]],[[0,3],[1,2]],[[0,2]],[[0,3]],
    [[0,3]],[[0,2]],[[0,1],[2,3]],[[0,1]],[[3,1]],[[2,1]],[[3,2]],[]];
  const side=grid*2+1;
  const links=new Map();
  function append(a,b){
    if(!links.has(a))links.set(a,new Set());
    links.get(a).add(b);
  }
  for(let y=0;y<grid-1;y++)for(let x=0;x<grid-1;x++){
    const i=y*grid+x;
    const state=mask[i]*8+mask[i+1]*4+mask[i+grid+1]*2+mask[i+grid];
    const top=2*y*side+2*x;
    const mid=[top+1,top+side+2,top+2*side+1,top+side];
    for(const [a,b] of segments[state]){
      append(mid[a],mid[b]);
      append(mid[b],mid[a]);
    }
  }
  const contours=[];
  while(links.size){
    const start=links.keys().next().value;
    let current=start;
    const points=[];
    do{
      points.push([(current%side)/2,Math.floor(current/side)/2]);
      const outgoing=links.get(current);
      if(!outgoing)break;
      const next=outgoing.values().next().value;
      outgoing.delete(next);
      if(!outgoing.size)links.delete(current);
      links.get(next)?.delete(current);
      if(!links.get(next)?.size)links.delete(next);
      current=next;
    }while(current!==start);
    if(current!==start||points.length<12)continue;
    const area=Math.abs(points.reduce((sum,[x,y],i)=>{
      const [nx,ny]=points[(i+1)%points.length];
      return sum+x*ny-nx*y;
    },0))/2;
    if(area>=28)contours.push({area,points});
  }
  return contours.sort((a,b)=>b.area-a.area).slice(0,2).map(({points})=>{
    const step=Math.max(2,Math.ceil(points.length/40));
    return points.filter((_,i)=>i%step===0);
  });
}

function traceHair(segmenter,head){
  let contours=[];
  segmenter.segment(head,result=>{
    const category=result.categoryMask;
    if(!category)return;
    const {width,height}=category;
    const classes=category.getAsUint8Array();
    const mask=new Uint8Array(grid*grid);
    for(let y=1;y<grid-1;y++)for(let x=1;x<grid-1;x++){
      const mx=Math.floor((x+.5)*width/grid),my=Math.floor((y+.5)*height/grid);
      if(classes[my*width+mx]===1)mask[y*grid+x]=1;
    }
    const cleaned=mask.slice();
    for(let y=1;y<grid-1;y++)for(let x=1;x<grid-1;x++){
      const i=y*grid+x;
      const count=mask[i-1]+mask[i+1]+mask[i-grid]+mask[i+grid]+mask[i];
      cleaned[i]=Number(count>=3);
    }
    contours=hairContours(cleaned);
  });
  return contours;
}

async function drawPortrait(bytes,type){
  const bitmap=await createImageBitmap(new Blob([bytes],{type}));
  const scale=Math.min(1,768/Math.max(bitmap.width,bitmap.height));
  const source=canvasOf(Math.max(1,Math.round(bitmap.width*scale)),Math.max(1,Math.round(bitmap.height*scale)));
  try{
    source.getContext('2d').drawImage(bitmap,0,0,source.width,source.height);
  }finally{bitmap.close()}
  const {face,hair}=await getEngines();
  const marks=face.detect(source).faceLandmarks[0];
  if(!marks||marks.length<478)return '';

  const oval=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];
  const xs=oval.map(i=>marks[i].x*source.width),ys=oval.map(i=>marks[i].y*source.height);
  const left=Math.min(...xs),right=Math.max(...xs),top=Math.min(...ys),bottom=Math.max(...ys);
  const faceWidth=right-left,faceHeight=bottom-top;
  if(Math.min(faceWidth,faceHeight)<16)return '';

  const span=Math.max(faceWidth*1.66,faceHeight*1.60);
  const offsetX=(left+right-span)/2,offsetY=top-faceHeight*.46;
  const head=canvasOf(384,384);
  const context=head.getContext('2d');
  context.fillStyle='#fff';
  context.fillRect(0,0,384,384);
  const zoom=384/span;
  context.drawImage(source,-offsetX*zoom,-offsetY*zoom,source.width*zoom,source.height*zoom);

  const point=i=>[(marks[i].x*source.width-offsetX)*grid/span,(marks[i].y*source.height-offsetY)*grid/span];
  const round=value=>clamp(Math.round(value),0,grid);
  const layers=[];
  function line(kind,points){
    const flattened=points.flatMap(p=>p.map(round));
    if(flattened.length>=6&&flattened.length<=96)layers.push([kind,...flattened]);
  }
  function marksLine(kind,ids){line(kind,ids.map(point))}

  marksLine(0,oval);
  for(const contour of traceHair(hair,head)??[])line(1,contour);
  marksLine(5,[70,63,105,66,107]);
  marksLine(5,[336,296,334,293,300]);
  for(const [ids,pupilId] of [[[33,160,159,158,133,153,145,144],468],[[362,385,386,387,263,373,374,380],473]]){
    const corners=[point(ids[0]),point(ids[4])];
    const center=point(pupilId);
    const eyeWidth=Math.abs(corners[0][0]-corners[1][0]);
    line(2,ids.map(i=>{const [x,y]=point(i);return [x,center[1]+(y-center[1])*1.16]}));
    const radius=clamp(eyeWidth*.145,1,2.4);
    line(3,Array.from({length:8},(_,i)=>[center[0]+radius*Math.cos(i*Math.PI/4),center[1]+radius*Math.sin(i*Math.PI/4)]));
  }
  marksLine(5,[94,19,1,4,45,220,115]);
  marksLine(2,[61,40,37,0,267,270,291,321,314,17,84,91]);
  marksLine(5,[78,82,13,312,308]);

  return 'portrait-lines:'+JSON.stringify(layers);
}

window.addEventListener('message',async event=>{
  if(event.source!==parent||event.data?.type!=='seal-portrait'||event.ports.length!==1)return;
  const reply=event.ports[0];
  const {bytes,mime}=event.data;
  try{
    if(!(bytes instanceof ArrayBuffer)||bytes.byteLength>10*1024*1024)throw Error('invalid input');
    reply.postMessage({trace:await drawPortrait(bytes,mime)});
  }catch{
    reply.postMessage({error:true});
  }finally{reply.close()}
});
