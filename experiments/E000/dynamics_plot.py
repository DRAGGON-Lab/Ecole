"""Offline linked charts for the E000.5 validation trace."""

import argparse
import json
from pathlib import Path

PAGE = """<!doctype html><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>E000.5 · Memory dynamics</title>
<style>
body{max-width:1070px;margin:auto;padding:3%;font:16px/1.45 system-ui;color:#132943;background:#f7f9fb}
h1{letter-spacing:-1px;margin:.25em 0}h2{font-size:17px;margin:0}
header{position:sticky;top:0;background:#f7f9fb;padding:10px 0;z-index:1}
input{width:100%;accent-color:#334b82}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(425px,100%),1fr));gap:14px}
section{background:white;border:1px solid #d7e0eb;padding:16px;border-radius:12px}
svg{width:100%;display:block;font-size:12px;cursor:crosshair}
output{font-variant-numeric:tabular-nums}small{font-size:14px;color:#52677a}
</style>
<small>DRAGGON LAB / E000.5 / SYNTHETIC VALIDATION</small>
<h1>How many writes can the cue survive?</h1>
<p>Every snapshot answers the same query. Only the fast weights change across the
replay curve. The trained parameters stay fixed throughout.</p>
<div id="restore"></div>
<header><label for="slider">Distractor writes · <output id="readout"></output></label>
<input id="slider" type="range" min="0" max="32" value="16"></header>
<main></main>
<p>Accuracy uses four digits. Loss uses the full vocabulary. The dotted line marks 25% chance.
Layer metrics start at write one. Gate values average unique channels.
Axes are scaled separately. Hover a chart or use the slider to inspect a write.</p>
<script>
const data=DATA;
const main=document.querySelector("main"), slider=document.querySelector("#slider");
const pct=x=>(100*x).toFixed(1)+"%";
document.querySelector("#restore").textContent="After 32 writes with normal histories and momentum: "+
 ["adaptive","restore_layer_1","restore_layer_2"].map((k,i)=>["no restoration","restore layer 1","restore layer 2"][i]+" "+pct(data.cases[k].accuracy)).join("  ·  ");
const views=[];
for(const [key,title] of Object.entries({accuracy:"Recall accuracy",bits:"Answer loss · bits",norm:"Fast-weight norm",cosine:"Cosine similarity to pre-distraction weights",update:"Size of each weight change",momentum:"Momentum norm",alpha:"α · decay gate",eta:"η · momentum gate",theta:"θ · learning-rate gate"})){
 const single=key==="accuracy"||key==="bits";
 const series=single?[data.curve.map(d=>d[key])]:data.layers.map(layer=>[null,...layer.map(d=>d[key])]);
 const vals=series.flat().filter(x=>x!==null);
 const lo=key==="accuracy"?0:Math.min(...vals),hi=key==="accuracy"?1:Math.max(...vals);
 const fmt=x=>key==="accuracy"?pct(x):Number(x).toPrecision(5);
 const x=i=>72+11*i,y=v=>145-123*(v-lo)/(hi-lo||1);
 const color=single?["#334b82"]:["#08746e","#bf5021"];
 const el=document.createElement("section"); main.append(el);
 el.innerHTML='<h2>'+title+'</h2><svg viewBox="0 0 446 178">'+
 [lo,hi].map(v=>'<text x="0" y="'+(y(v)+4)+'">'+fmt(v)+'</text><path stroke="#dde5ef" d="M72 '+y(v)+'h352"/>').join("")+
 (key==="accuracy"?'<path stroke="#aa6545" stroke-dasharray="4" d="M72 '+y(.25)+'h352"/>':'')+
 [0,8,16,24,32].map(i=>'<text text-anchor="middle" x="'+x(i)+'" y="167">'+i+'</text>').join("")+
 series.map((a,j)=>'<polyline fill="none" stroke="'+color[j]+'" stroke-width="2.5" points="'+a.map((v,i)=>v===null?"":x(i)+","+y(v)).join(" ")+'"/>').join("")+
 '<line y1="10" y2="149" stroke="#76879c"/></svg><output></output>';
 const svg=el.querySelector("svg");
 svg.onpointermove=e=>{slider.value=Math.round(((e.clientX-svg.getBoundingClientRect().left)*446/svg.clientWidth-72)/11); draw()};
 views.push(i=>{const line=svg.querySelector("line");for(const k of ["x1","x2"])line.setAttribute(k,x(i));
 el.querySelector("output").innerHTML=series.map((a,j)=>'<b style="color:'+color[j]+'">'+(single?"":"Layer "+(j+1)+" · ")+(a[i]===null?"—":fmt(a[i]))+'</b>').join(" &nbsp; ")});
}
function draw(){const i=Number(slider.value);document.querySelector("#readout").value=i+" / 32 · "+pct(data.curve[i].accuracy)+" recall";views.forEach(f=>f(i))}
slider.oninput=draw;draw();
</script>"""


def plot(path):
    data = json.loads(path.read_text())
    payload = json.dumps({k: data[k] for k in ("curve", "cases", "layers")}, allow_nan=False)
    path.with_suffix(".html").write_text(
        PAGE.replace("=DATA;", "=" + payload.replace("<", r"\u003c") + ";")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    plot(parser.parse_args().path)
