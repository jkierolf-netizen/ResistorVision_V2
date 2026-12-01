"use strict";
// All inference, preprocessing and decoding run off the UI thread.
importScripts("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.min.js", "./decoder.js");
let config, session, inputCanvas, inputCtx, inputBuffer;
let inFlight = false;
function preprocess(source, region, rotation = 0) {
    const {x, y, w:sourceWidth, h:sourceHeight} = region;
    const sideways = rotation === -90;
    const width = sideways ? sourceHeight : sourceWidth;
    const height = sideways ? sourceWidth : sourceHeight;

    const size = config.input_size;

    const ratio = Math.min(
        size / width,
        size / height
    );

    const newWidth = Math.round(width * ratio);
    const newHeight = Math.round(height * ratio);

    const left = Math.round(
        (size - newWidth) / 2 - 0.1
    );

    const top = Math.round(
        (size - newHeight) / 2 - 0.1
    );

    inputCtx.fillStyle = "rgb(114,114,114)";

    inputCtx.fillRect(0, 0, size, size);

    inputCtx.save();
    inputCtx.translate(left, top);
    // Rotate into the model canvas without creating another full-size frame.
    if (sideways) {
        inputCtx.translate(0, newHeight);
        inputCtx.rotate(-Math.PI / 2);
    } else if (rotation === 180) {
        inputCtx.translate(newWidth, newHeight);
        inputCtx.scale(-1, -1);
    }
    inputCtx.drawImage(source, x, y, sourceWidth, sourceHeight, 0, 0,
        sideways ? newHeight : newWidth, sideways ? newWidth : newHeight);

    inputCtx.restore();
    const rgba = inputCtx.getImageData(
        0, 0, size, size
    ).data;

    const pixels = size * size;

    const data = inputBuffer;

    for (let i = 0; i < pixels; i++) {

        data[i] = rgba[i * 4] / 255;

        data[pixels + i] =
            rgba[i * 4 + 1] / 255;

        data[pixels * 2 + i] =
            rgba[i * 4 + 2] / 255;
    }

    return {

        tensor: new ort.Tensor(
            "float32",
            data,
            [1, 3, size, size]
        ),

        metadata: {
            ratio,
            left,
            top,
            width,
            height
        }
    };
}

function intersectionOverUnion(a, b) {

    const x1 = Math.max(a[0], b[0]);
    const y1 = Math.max(a[1], b[1]);

    const x2 = Math.min(a[2], b[2]);
    const y2 = Math.min(a[3], b[3]);

    const intersection =
        Math.max(0, x2 - x1) *
        Math.max(0, y2 - y1);

    const areaA =
        Math.max(0, a[2] - a[0]) *
        Math.max(0, a[3] - a[1]);

    const areaB =
        Math.max(0, b[2] - b[0]) *
        Math.max(0, b[3] - b[1]);

    const union = areaA + areaB - intersection;

    return union > 0 ? intersection / union : 0;
}

function classAwareNMS(candidates) {

    candidates.sort(
        (a, b) => b.confidence - a.confidence
    );

    const selected = [];

    for (const candidate of candidates) {

        const overlaps = selected.some(
            previous =>
                previous.classId === candidate.classId &&
                intersectionOverUnion(
                    previous.box,
                    candidate.box
                ) > config.nms_iou
        );

        if (!overlaps)
            selected.push(candidate);

        if (selected.length >= 300)
            break;
    }

    return selected;
}

function postprocess(output, metadata) {

    const data = output.data;

    const channels = output.dims[1];
    const count = output.dims[2];

    if (
        output.dims[0] !== 1 ||
        channels !== 4 + config.num_classes ||
        count !== config.output_shape[2]
    ) {
        throw new Error("Unexpected ONNX output shape.");
    }

    const candidates = [];

    for (let i = 0; i < count; i++) {

        let bestScore = -Infinity;
        let bestClass = -1;

        for (let c = 0; c < config.num_classes; c++) {

            const score = data[(4 + c) * count + i];

            if (score > bestScore) {

                bestScore = score;
                bestClass = c;
            }
        }

        if (bestClass < 0 || !Number.isFinite(bestScore) || bestScore < (bestClass === 0 ? config.roi.body_min : config.roi.raw_band_min))
            continue;

        const x = data[i];
        const y = data[count + i];
        const w = data[2 * count + i];
        const h = data[3 * count + i];

        if (
            ![x, y, w, h].every(Number.isFinite) ||
            w <= 0 || h <= 0
        ) {
            continue;
        }

        candidates.push({

            classId: bestClass,

            class: config.class_names[bestClass],

            confidence: bestScore,

            box: [
                x - w / 2,
                y - h / 2,
                x + w / 2,
                y + h / 2
            ]
        });
    }

    const selected = classAwareNMS(candidates);

    const {
        ratio,
        left,
        top,
        width,
        height
    } = metadata;

    const clamp = (v, max) =>
        Math.max(0, Math.min(max, v));

    const detections = [];

    for (const detection of selected) {

        const box = detection.box;

        const x1 = clamp((box[0] - left) / ratio, width);
        const y1 = clamp((box[1] - top) / ratio, height);

        const x2 = clamp((box[2] - left) / ratio, width);
        const y2 = clamp((box[3] - top) / ratio, height);

        if (x2 <= x1 || y2 <= y1)
            continue;

        detections.push({

            ...detection,

            box: [x1, y1, x2, y2],

            center: [
                (x1 + x2) / 2,
                (y1 + y2) / 2
            ]
        });
    }

    return detections;
}



function region(x, y, w, h, width, height) {
    const left = Math.max(0, Math.floor(x));
    const top = Math.max(0, Math.floor(y));
    return {
        x: left, y: top,
        w: Math.min(width, Math.ceil(x + w)) - left,
        h: Math.min(height, Math.ceil(y + h)) - top
    };
}

function centerRegion(width, height) {
    const w = width * config.roi.width_fraction;
    const h = height * config.roi.height_fraction;
    return region((width - w) / 2, (height - h) / 2, w, h, width, height);
}

function offsetDetection(detection, {x, y}) {
    const [left, top, right, bottom] = detection.box;
    return {
        ...detection,
        box: [left + x, top + y, right + x, bottom + y],
        center: [detection.center[0] + x, detection.center[1] + y]
    };
}

function boxArea([left, top, right, bottom]) {
    return (right - left) * (bottom - top);
}

function overlapArea(a, b) {
    return Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) *
        Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
}

function sameBody(a, b) {
    return intersectionOverUnion(a.box, b.box) >= 0.33 ||
        overlapArea(a.box, b.box) >= 0.80 * Math.min(boxArea(a.box), boxArea(b.box));
}

function mergeBodies(detections) {
    const bodies = [];
    for (const detection of detections.filter(d => d.class === "resistor").sort((a, b) => b.confidence - a.confidence)) {
        const duplicate = bodies.find(body => sameBody(body, detection));
        if (!duplicate) {
            bodies.push({...detection});
            continue;
        }
        // A second box can cover the other half of one body.
        const [a, b] = [duplicate.box, detection.box];
        if (detection.confidence >= duplicate.confidence * 0.73) {
            duplicate.box = [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[2], b[2]), Math.max(a[3], b[3])];
            const [x1, y1, x2, y2] = duplicate.box;
            duplicate.center = [(x1 + x2) / 2, (y1 + y2) / 2];
        }
    }
    return bodies;
}

function touchesEdge(body, crop) {
    const [left, top, right, bottom] = body.box;
    const inset = Math.max(2, Math.min(crop.w, crop.h) * 0.012);
    return left - crop.x < inset || top - crop.y < inset ||
        crop.x + crop.w - right < inset || crop.y + crop.h - bottom < inset;
}

function sameBand(a, b) {
    const smaller = Math.min(boxArea(a.box), boxArea(b.box));
    const dx = Math.abs(a.center[0] - b.center[0]);
    const dy = Math.abs(a.center[1] - b.center[1]);
    return overlapArea(a.box, b.box) >= 0.55 * smaller &&
        dx <= 0.45 * Math.min(a.box[2] - a.box[0], b.box[2] - b.box[0]) &&
        dy <= 0.45 * Math.min(a.box[3] - a.box[1], b.box[3] - b.box[1]);
}

function bandsOnBody(detections, body, margin) {
    const eligible = detections.filter(d => d.class !== "resistor" &&
        insideResistor(d.center, body.box, margin) &&
        overlapArea(d.box, body.box) >= 0.60 * boxArea(d.box)
    ).sort((a, b) => b.confidence - a.confidence);
    const bands = [];
    for (const candidate of eligible) {
        if (!bands.some(band => sameBand(band, candidate))) bands.push(candidate);
    }
    return bands;
}

function spansBody(bands, body, angleDegrees, fraction) {
    const angle = angleDegrees * Math.PI / 180;
    const ux = Math.cos(angle), uy = Math.sin(angle);
    const positions = bands.map(band => band.center[0] * ux + band.center[1] * uy);
    const [x1, y1, x2, y2] = body.box;
    const length = (x2 - x1) * Math.abs(ux) + (y2 - y1) * Math.abs(uy);
    return Math.max(...positions) - Math.min(...positions) >= fraction * length;
}

function identifyBody(body, detections, crop, settings) {
    const bands = bandsOnBody(detections, body, settings.resistor_box_margin);
    const accepted = bands.filter(band => band.confidence >= config.roi.band_min);
    let decoded = decodeDetections([body, ...accepted], settings);
    const clipped = touchesEdge(body, crop);
    if (clipped) decoded = decoderFailure("crop_edge", accepted.length);
    if (decoded.status === "success") {
        const threeBands = accepted.length === 3;
        const minimumConfidence = threeBands ? config.roi.three_band_min : config.roi.band_min;
        const weakBands = accepted.some(band => band.confidence < minimumConfidence);
        // A distinct weak fourth or fifth band makes the shorter decode unsafe.
        const extraBand = bands.some(band => {
            if (band.confidence < config.roi.extra_band_min || band.confidence >= config.roi.band_min) return false;
            const trial = decodeDetections([body, ...accepted, band], {...settings, automatic_recognition_bands: [4, 5]});
            return ["success", "ambiguous_direction", "invalid_color_sequence"].includes(trial.status);
        });
        if (body.confidence < config.roi.body_success_min ||
            decoded.mean_band_confidence < config.roi.mean_band_min || weakBands ||
            (accepted.length < 5 && extraBand)) {
            decoded = decoderFailure("uncertain_bands", accepted.length);
        } else if (!spansBody(accepted, body, decoded.angle_degrees, threeBands ? 0.45 : 0.38)) {
            decoded = decoderFailure("unclear_band_alignment", accepted.length);
        }
    }
    return {body, bands, accepted, decoded, clipped};
}

function buildPass(raw, crop, label, settings) {
    const candidates = mergeBodies(raw).map(body => identifyBody(body, raw, crop, settings));
    const supported = candidates.filter(candidate => !candidate.clipped &&
        candidate.body.confidence >= config.roi.body_success_min &&
        candidate.accepted.filter(band => band.confidence >= config.roi.mean_band_min).length >= 2);
    if (supported.length > 1) {
        return {label, raw, candidates, detections: [], decoded: decoderFailure("multiple_resistors")};
    }
    const best = candidates.sort((a, b) => candidateRank(b) - candidateRank(a))[0];
    return {
        label, raw, candidates,
        detections: best ? [best.body, ...best.accepted] : [],
        decoded: best?.decoded ?? decoderFailure("no_resistor")
    };
}

function candidateRank(candidate) {
    if (candidate.decoded.status === "success") return 100 + candidate.decoded.mean_band_confidence;
    return (candidate.clipped ? 0 : 10) + Math.min(5, candidate.accepted.length) + candidate.body.confidence;
}

function frameCoordinates(detection, crop, rotation) {
    const [x1, y1, x2, y2] = detection.box;
    const [cx, cy] = detection.center;
    if (rotation === 180) {
        return offsetDetection({
            ...detection, box:[crop.w-x2,crop.h-y2,crop.w-x1,crop.h-y1],
            center:[crop.w-cx,crop.h-cy]
        }, crop);
    }
    if (rotation === -90) {
        return offsetDetection({
            ...detection, box:[crop.w-y2,x1,crop.w-y1,x2],
            center:[crop.w-cy,cx]
        }, crop);
    }
    return offsetDetection(detection, crop);
}

async function inferPass(bitmap, crop, label, settings, rotation = 0) {
    const {tensor, metadata} = preprocess(bitmap, crop, rotation);
    let outputs;
    try {
        outputs = await session.run({[config.input_name]: tensor});
        const raw = postprocess(outputs[config.output_name], metadata)
            .map(detection => frameCoordinates(detection, crop, rotation));
        return {...buildPass(raw, crop, label, settings), crop, rotation};
    } finally {
        tensor.dispose();
        if (outputs) Object.values(outputs).forEach(output => output.dispose());
    }
}

function checkedPass(bitmap, pass, settings, live) {
    if (!pass.candidates.length || pass.decoded.status === "multiple_resistors") return null;
    if (pass.decoded.status !== "success" && !live) return null;

    const profile = inspectStripes(bitmap, pass.candidates[0], [pass], settings);
    const result = profile?.result?.decoded;
    if (!result || needsExtraView(result)) return null;

    if (pass.decoded.status === "success" && result.colors.join() === pass.decoded.colors.join())
        return pass;

    // A clear four/five-band profile can finish after the first pass when
    // every stripe has a matching CNN detection and most have strong support.
    const strongBands = profile.bands.filter(band => band.strong).length;
    if (live && result.band_count >= 4 && strongBands >= result.band_count - 1 &&
        profile.bands.every(band => band.supported)) return profile.result;
    return null;
}

function needsExtraView(result) {
    return result.band_count === 4 && !['gold','silver'].includes(result.colors.at(-1));
}

async function scanBitmap(bitmap, settings, live) {
    const {width,height} = bitmap;
    const full = {x:0,y:0,w:width,h:height};
    const center = centerRegion(width,height);
    const views = live ? [[center,"center_roi"],[full,"full"]] : [[full,"full"],[center,"center_roi"]];
    const passes = [];
    for (const [crop,label] of views) {
        const pass = await inferPass(bitmap,crop,label,settings);
        passes.push(pass);
        if (pass.decoded.status === "multiple_resistors") return {chosen:pass,passes};
        const verified = checkedPass(bitmap, pass, settings, live);
        if (verified) return {chosen:verified,passes};
    }

    const assess = () => {
        const candidates = passes.flatMap(pass=>pass.candidates)
            .filter(candidate=>!candidate.clipped)
            .sort((a,b)=>candidateRank(b)-candidateRank(a));
        const checked = candidates.slice(0,5).map(candidate=>inspectStripes(bitmap,candidate,passes,settings));
        const results = checked.flatMap(check=>check?.result ? [check.result]:[]);
        const sequences = new Set(results.map(pass=>pass.decoded.colors.join()));
        const conflict = sequences.size > 1 || results.some(result=>!sameBody(result.detections[0],results[0].detections[0]));
        return {candidates,checked,result:results.length&&!conflict?results[0]:null,conflict};
    };

    let evidence = assess();
    const first = evidence.candidates[0];
    const partial = passes.find(pass => pass.raw.some(d => d.class !== "resistor" && d.confidence >= .22));
    if ((!evidence.result || needsExtraView(evidence.result.decoded)) && (first || partial)) {
        const original = first ? passes.find(pass => pass.candidates.includes(first))
            : passes.find(pass => pass.label === "full") ?? partial;
        const box = first?.body.box;
        const sideways = !box || box[3] - box[1] > 1.25 * (box[2] - box[0]);
        const rotation = sideways ? -90 : 180;
        const alternate = await inferPass(bitmap, original.crop, original.label, settings, rotation);
        passes.push(alternate);
        if (alternate.decoded.status === "multiple_resistors") return {chosen:alternate,passes};
        evidence = assess();
    }
    if (evidence.result) {
        const result=evidence.result.decoded;
        const oppositeTolerance=needsExtraView(result) && passes.some(pass=>pass.decoded.status==='success' &&
            pass.decoded.band_count===4 && pass.decoded.colors.slice(0,-1).join()===result.colors.slice(0,-1).join() &&
            ['gold','silver'].includes(pass.decoded.colors.at(-1)));
        if (!oppositeTolerance) return {chosen:evidence.result,passes};
        evidence.conflict=true;
    }

    // A verified repeat can rescue colors outside the tan/blue profile rules.
    // A conflicting visible count or a three-band result requires another frame.
    const complete = passes.filter(pass=>pass.decoded.status==='success' &&
        pass.decoded.band_count>=4 && pass.decoded.mean_band_confidence>=.53);
    if (!evidence.conflict && complete.length>=2) {
        const reference=complete[0];
        const agrees=complete.every(pass=>pass.decoded.colors.join()===reference.decoded.colors.join() &&
            sameBody(pass.detections[0],reference.detections[0]));
        const countAgrees=evidence.checked.every(check=>!check || check.count<3 || check.count===reference.decoded.band_count);
        if (agrees && countAgrees) return {chosen:reference,passes};
    }

    const recovered = recoverBodyProfile(bitmap,evidence.candidates,settings);
    if (recovered && !evidence.conflict && !evidence.checked.some(check=>check&&check.count>recovered.decoded.band_count))
        return {chosen:recovered,passes};

    const best = evidence.candidates[0];
    const chosen = passes.find(pass=>pass.candidates.includes(best)) ?? passes[0];
    if (chosen.decoded.status === "success" || evidence.conflict)
        return {chosen:{...chosen,decoded:decoderFailure("uncertain_bands",chosen.decoded.band_count)},passes};
    return {chosen,passes};
}

// Use recurring body paint on either side of a stripe to check the CNN's count
// and to read clear stripes omitted by the CNN. This never localizes a body.
function stripeAxis(body, bands) {
    const [x1,y1,x2,y2] = body.box;
    const horizontal = x2 - x1 >= y2 - y1;
    const major = horizontal ? 0 : 1;
    const length = body.box[major+2] - body.box[major];
    const slopes = [];
    for (const a of bands) {
        for (const b of bands) {
            const run = b.center[major] - a.center[major];
            if (run < .26 * length || a.confidence < .20 || b.confidence < .20) continue;
            const slope = (b.center[1-major] - a.center[1-major]) / run;
            if (Math.abs(slope) <= 1.15) slopes.push(slope);
        }
    }
    const medianSlope = slopes.length ? median(slopes) : 0;
    const slope = Math.abs(medianSlope) < .16 && length > 2 * Math.min(x2-x1,y2-y1) ? 0 : medianSlope;
    const axis = horizontal ? [1,slope] : [slope,1];
    const norm = Math.hypot(...axis);
    return axis.map(n => n/norm);
}

function profileBody(candidate, passes) {
    const body = candidate.body;
    let bounds = [...body.box];
    for (const pass of passes) {
        for (const d of pass.raw) {
            if (d.class !== 'resistor' || d.confidence < .40 || overlapArea(d.box, body.box) < .32 * Math.min(boxArea(d.box),boxArea(body.box))) continue;
            bounds = bounds.map((edge,i) => i<2 ? Math.min(edge,d.box[i]) : Math.max(edge,d.box[i]));
        }
    }
    const [x1,y1,x2,y2]=bounds;
    if (boxArea(bounds) > boxArea(body.box)*2.5) return body;
    return {...body,box:bounds,center:[(x1+x2)/2,(y1+y2)/2]};
}

function readStripeGrid(bitmap, body, axis) {
    const [ux,uy] = axis;
    const [x,y] = body.center;
    const [left,top,right,bottom] = body.box;
    const [start,end] = lineBoxInterval(body.center,axis,body.box);
    const length = end - start;
    if (length < 50) return null;
    const thickness = Math.min(right-left,bottom-top) /
        (Math.max(Math.abs(ux),Math.abs(uy)) + .95*Math.min(Math.abs(ux),Math.abs(uy)));
    const half = thickness * .26;
    const width = 200, height=11;
    const offset = length*.40;
    const x0=x+(start-offset)*ux, y0=y+(start-offset)*uy;
    const along=width/(length+2*offset), across=height/(2*half);
    const point=(i,t=0)=>[x0+i*ux/along-t*uy,y0+i*uy/along+t*ux];
    const canvas = new OffscreenCanvas(width,height);
    const ctx = canvas.getContext('2d',{willReadFrequently:true});
    ctx.setTransform(ux*along,-uy*across,uy*along,ux*across,-(ux*x0+uy*y0)*along,(uy*x0-ux*y0)*across+height/2);
    ctx.drawImage(bitmap,0,0);
    const pixels=ctx.getImageData(0,0,width,height).data;
    const grid=Array.from({length:width},(_,i)=>Array.from({length:height},(_,j)=>{
        const off=4*(j*width+i);
        return [pixels[off],pixels[off+1],pixels[off+2]];
    }));
    const rgb=grid.map(col=>[0,1,2].map(c=>median(col.map(p=>p[c]))));
    const position=([x,y])=>((x-x0)*ux+(y-y0)*uy)*along;
    return {grid,rgb,point,position,half,length,offset,along};
}

function colorDistance(a,b) {
    return Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2])/Math.sqrt(3);
}
function lightness([r,g,b]) {
    return .21*r+.72*g+.07*b;
}

function boxStripes(strip) {
    const {grid,rgb,length,offset,along}=strip;
    const lo=Math.round(offset*along), hi=Math.round((offset+length)*along);
    const material=rgb.slice(lo,hi);
    // Estimate the paint color from the most frequent stable color between bands.
    const tolerance = c => Math.max(10, lightness(c)*.106);
    const score = c => material.filter(p=>colorDistance(c,p)<=tolerance(c)).length;
    const samples=material.filter((c,i)=>i%3===1 && colorDistance(c,material[i+1]??c)<5);
    if (!samples.length) return null;
    const paint=samples.reduce((best,c)=>score(c)>score(best)?c:best);
    if(score(paint)<material.length*.23) return null;
    const threshold=Math.max(13,lightness(paint)*.13);
    const bluePaint=paint[2]-paint[0]>=26 && paint[2]-paint[1]>=12;
    const tanPaint=paint[0]-paint[2]>=12 && paint[0]>=paint[1]+4;
    if(!bluePaint&&!tanPaint) return null;
    const mask=rgb.map(c=>colorDistance(c,paint)>=threshold);
    const stable=mask.map((v,i)=>mask[i-1]===mask[i+1]?mask[i-1]:v);
    const bands=[];
    for(let i=0;i<rgb.length;) {
        let j=i+1;
        while(j<rgb.length&&stable[j]===stable[i])j++;
        const width=(j-i)/along;
        if(stable[i] && i>2 && j<rgb.length-2 && width>=length*.019 && width<=length*.18){
            const center=Math.floor((i+j)/2);
            const patch=rgb.slice(Math.floor((i+center)/2),Math.ceil((j+center)/2));
            const color=[0,1,2].map(c=>median(patch.map(p=>p[c])));
            // A physical band crosses the midsection. Isolated flecks or highlights do not.
            const stableAcross=grid[center].slice(1,-1).filter(row=>colorDistance(row,paint)>threshold*.85).length;
            if(stableAcross>=6)bands.push({i,j,center,color});
        }
        i=j;
    }
    return {paint,bluePaint,bands};
}

function classifyStripe(color, paint, bluePaint, votes) {
    const [r,g,b]=color, intensity=lightness(color), base=lightness(paint);
    const goldVote=votes.find(d=>d.class==='gold' && d.confidence>=.30);
    if (g>r+5 && g>b+10) return 'green';
    if (r>g+65 && r>b+105 && r>=150 && g<r*.58 && b<r*.15) return 'orange';
    if (bluePaint ? (r>=g-7 && g>=b+12 && r>=paint[0]*1.30) :
        (r>=g+10 && g>=r*.55 && g>=b+Math.max(16,(paint[1]-paint[2])*1.12))) return 'gold';
    if (goldVote && r>=g-3 && g>=r*.66 && r-b<Math.max(55,paint[0]-paint[2]+10)) return 'gold';
    if (intensity<base*.58 && Math.max(r,g,b)-Math.min(r,g,b)<Math.max(12,intensity*(bluePaint?.55:.27))) return 'black';
    if (bluePaint && r-g>=13 && r-b>=10 && r<135) return 'brown';
    if (!bluePaint && r-g>=Math.max(21,paint[0]*.215) && r-b>=14 && r>=paint[0]*.56) return 'red';
    if (!bluePaint && r-g>=8 && r-b>=10 && r<paint[0]*.73) return 'brown';
    const strong=votes.filter(d=>d.confidence>=.54);
    if (strong.length && strong.every(d=>d.class===strong[0].class)) return strong[0].class;
    return null;
}

function addMetallicStripe(strip, bands, detections, paint) {
    const gold = detections.filter(d=>d.class==='gold' && d.confidence>=.30).sort((a,b)=>b.confidence-a.confidence);
    const span = strip.length * strip.along;
    for (const marker of gold) {
        const center = Math.round(strip.position(marker.center));
        if (center < 15 || center > strip.rgb.length-16 || bands.some(band=>Math.abs(center-band.center)<span*.095)) continue;
        const radius = Math.max(2,Math.round(span*.028));
        const patch = strip.rgb.slice(center-radius,center+radius+1);
        const color = [0,1,2].map(c=>median(patch.map(p=>p[c])));
        const [r,g,b] = color;
        const intensity=lightness(color);
        const left=median(strip.rgb.slice(center-3*radius,center-2*radius).map(lightness));
        const right=median(strip.rgb.slice(center+2*radius+1,center+3*radius+1).map(lightness));
        if (r>=g-3 && g>=r*.67 && r-b<55 && intensity<lightness(paint)*.98 &&
            Math.min(left,right)-intensity>=4) {
            bands.push({i:center-radius,j:center+radius,center,color});
            return;
        }
    }
}

function inspectStripes(bitmap, candidate, passes, settings) {
    if (candidate.clipped || candidate.body.confidence<.48) return null;
    const body=profileBody(candidate,passes);
    const nearby=passes.flatMap(pass=>pass.raw).filter(d=>d.class!=='resistor' && insideResistor(d.center,body.box,.22));
    const axis=stripeAxis(body,nearby);
    const strip=readStripeGrid(bitmap,body,axis);
    if(!strip)return null;
    const signal=boxStripes(strip);
    if(!signal || signal.bands.length<2) return null;
    const {bands,paint,bluePaint}=signal;
    if(!bluePaint) addMetallicStripe(strip,bands,nearby,paint);
    bands.sort((a,b)=>a.center-b.center);
    const [ux,uy]=axis;
    const labelled=bands.map(({i,j,center,color})=>{
        const point=strip.point(center);
        const votes=nearby.filter(d=>{
            const [x,y]=d.center.map((value,n)=>value-point[n]);
            return Math.abs(x*ux+y*uy)<=Math.max((j-i)/strip.along*.58,strip.length*.025) &&
                Math.abs(x*uy-y*ux)<=strip.half*2.15;
        });
        const name=classifyStripe(color,paint,bluePaint,votes);
        const vertices=[strip.point(i,-strip.half),strip.point(i,strip.half),strip.point(j,-strip.half),strip.point(j,strip.half)];
        const x=vertices.map(p=>p[0]),y=vertices.map(p=>p[1]);
        const position=(center/strip.along-strip.offset)/strip.length;
        const capOrReflection = !name && !votes.some(d=>d.confidence>=.18) &&
            (position < .14 || position > .86 || lightness(color)-lightness(paint) >= 6);
        if(capOrReflection) return null;
        return {class:name,confidence:0,center:point,box:[Math.min(...x),Math.min(...y),Math.max(...x),Math.max(...y)],source:'profile',
            supported:votes.some(d=>d.class===name && d.confidence>=.18),
            strong:votes.some(d=>d.class===name && d.confidence>=.43)};
    }).filter(Boolean);
    if(labelled.length<3 || labelled.length>5 || !labelled.every(d=>d.class))
        return {count:labelled.length,bands:labelled};
    const support=labelled.filter(d=>d.supported).length;
    const strong=labelled.some(d=>d.strong);
    if(support<2||!strong)return {count:labelled.length,bands:labelled};
    const decoded=decodeDetections([body,...labelled],{...settings,resistor_box_margin:.23});
    if(decoded.status!=='success' || !spansBody(labelled,body,decoded.angle_degrees,.42))
        return {count:labelled.length,bands:labelled};
    // Three-band images with a metallic outer stripe are easily confused
    // with a four-band resistor whose fourth stripe has dropped out.
    if(decoded.band_count===3 && (!labelled.every(d=>d.strong) || decoded.colors.some(c=>c==='gold'||c==='silver')))
        return {count:labelled.length,bands:labelled};
    return {count:labelled.length,bands:labelled,result:{
        label:'body_profile',detections:[body,...labelled],
        decoded:{...decoded,mean_band_confidence:null,evidence:'color_profile'}
    }};
}

// Tan four-band bodies sometimes yield only one strong CNN color and a weak
// gold marker. Read the image strip through those two CNN anchors before rejecting.
function recoverBodyProfile(bitmap, candidates, settings) {
    if (!settings.automatic_recognition_bands.includes(4)) return null;
    for (const candidate of candidates.slice(0, 3)) {
        if (candidate.clipped || candidate.body.confidence < config.roi.profile_body_min) continue;
        const gold = candidate.bands.find(band => band.class === "gold");
        const reference = candidate.bands.find(band => ["brown", "red", "green"].includes(band.class) &&
            band.confidence >= config.roi.profile_reference_min);
        if (!gold || !reference) continue;

        const strip = readBodyStrip(bitmap, candidate.body, reference, gold);
        if (!strip) continue;
        const bands = classifyStrip(strip, candidate.bands, gold);
        if (!bands || !bands.some(band => band.class === reference.class &&
            insideResistor(reference.center, band.box, 0.35))) continue;

        const decoded = decodeDetections([candidate.body, ...bands], settings);
        if (decoded.status === "success" && spansBody(bands, candidate.body, decoded.angle_degrees, 0.45)) {
            return {
                label: "body_profile", detections: [candidate.body, ...bands],
                decoded: {...decoded, mean_band_confidence: null, evidence: "color_profile"}
            };
        }
    }
    return null;
}

function median(values) {
    const ordered = [...values].sort((a, b) => a - b);
    return ordered[Math.floor(ordered.length / 2)];
}

function readBodyStrip(bitmap, body, reference, gold) {
    const [dx, dy] = gold.center.map((value, i) => value - reference.center[i]);
    const distance = Math.hypot(dx, dy);
    const [left, top, right, bottom] = body.box;
    const minor = Math.min(right - left, bottom - top);
    if (distance < Math.max(9, 0.38 * minor)) return null;

    const ux = dx / distance, uy = dy / distance;
    const [mx, my] = body.center;
    // Use the band centers for the axis and sample through the center of the body.
    const [start, end] = lineBoxInterval([mx, my], [ux, uy], body.box);
    const length = end - start;
    if (length < Math.max(56, 1.6 * minor)) return null;

    const width = 144, height = 7, half = minor * 0.19;
    const x0 = mx + ux * start, y0 = my + uy * start;
    const point = (i, offset = 0) => [x0 + ux * length * i / width - uy * offset,
        y0 + uy * length * i / width + ux * offset];
    const along = width / length, across = height / (2 * half);
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d", {willReadFrequently: true});
    ctx.setTransform(ux * along, -uy * across, uy * along, ux * across,
        -(ux * x0 + uy * y0) * along, (uy * x0 - ux * y0) * across + height / 2);
    ctx.drawImage(bitmap, 0, 0);
    const image = ctx.getImageData(0, 0, width, height).data;
    const rgb = Array.from({length: width}, (_, x) =>
        [0, 1, 2].map(channel => median(Array.from({length: height}, (_, y) => image[4 * (y * width + x) + channel]))));
    return {rgb, point, half};
}

function classifyStrip({rgb, point, half}, cnnBands, gold) {
    const width = rgb.length;
    const inset = Math.ceil(width * 0.055);
    const end = width - inset;
    const baseline = [0, 1, 2].map(c => median(rgb.slice(inset, end).map(color => color[c])));
    const [baseR, baseG, baseB] = baseline;
    // This fallback is calibrated for tan bodies with visible, separated bands.
    if (baseR < 70 || baseG < 52 || baseR - baseG < 3 || baseG - baseB < 10) return null;
    // Metallic gold may differ only slightly from tan. Compare the CNN marker
    // with nearby tan pixels on both sides of its box rather than with the whole body.
    const neighbors = rgb.filter(([r, g, b], i) => i >= inset && i < end &&
        insideResistor(point(i), gold.box, 0.70) && !insideResistor(point(i), gold.box) &&
        Math.abs((r - g) - (baseR - baseG)) < 12 && Math.abs((g - b) - (baseG - baseB)) < 15);
    if (neighbors.length < 5) return null;
    const [goldR, goldG, goldB] = [0, 1, 2].map(channel => median(neighbors.map(color => color[channel])));

    function classify(i) {
        const [r, g, b] = rgb[i];
        const dr = baseR - r, dg = baseG - g, db = baseB - b;
        if (g - r >= 6 && g - b >= 13 && dr >= 18) return "green";
        if (r - g >= 26 && r >= g * 1.6 && dg >= 26 && r >= baseR * 0.53) return "red";
        if (r < baseR * 0.62 && g < baseG * 0.60 && r - g >= 8 && r - b >= 14) return "brown";
        const gr = goldR - r, gg = goldG - g, gb = goldB - b;
        if (gr >= 5 && gg >= 5 && gb >= 7 && gr + gg + gb >= 20 && r > g && g - b >= 12 &&
            Math.abs((r - g) - (goldR - goldG)) < 12 &&
            insideResistor(point(i), gold.box, 0.35)) return "gold";
        if (dr > 24 || dg > 24 || db > 25 ||
            Math.max(Math.abs(r - g - baseR + baseG), Math.abs(g - b - baseG + baseB)) > 33) return "unknown";
        return "body";
    }

    const labels = rgb.map((_, i) => i >= inset && i < end ? classify(i) : "body");
    // A single noisy column should not split a stripe.
    const smooth = labels.map((label, i) => labels[i - 1] === labels[i + 1] ? labels[i - 1] : label);
    const runs = [];
    for (let start = inset; start < end;) {
        const color = smooth[start];
        let stop = start + 1;
        while (stop < end && smooth[stop] === color) stop++;
        if (color !== "body" && stop - start >= Math.ceil(width * 0.024)) {
            const previous = runs.at(-1);
            // A metallic stripe may have a small reflective patch within the CNN box.
            if (color === "gold" && previous?.color === "gold" &&
                start - previous.stop <= width * 0.05 &&
                smooth.slice(previous.stop, start).every(label => label === "body")) {
                previous.stop = stop;
            } else {
                runs.push({start, stop, color});
            }
        }
        start = stop;
    }
    if (runs.length !== 4 || runs[3].color !== "gold" ||
        runs.slice(0, 3).some(run => run.color === "gold" || run.color === "unknown") ||
        runs.some(run => run.stop - run.start > width * 0.18)) return null;

    const bands = runs.map(({start, stop, color}) => {
        const corners = [point(start, -half), point(start, half), point(stop, -half), point(stop, half)];
        const x = corners.map(p => p[0]), y = corners.map(p => p[1]);
        return {class: color, center: point((start + stop) / 2),
            box: [Math.min(...x), Math.min(...y), Math.max(...x), Math.max(...y)], confidence: 0, source: "profile"};
    });
    // Reject conflicts with any other confident CNN band inside the body.
    return cnnBands.filter(band => band.confidence >= config.roi.mean_band_min || band === gold)
        .every(cnn => bands.some(band => band.class === cnn.class && insideResistor(cnn.center, band.box, 0.55))) ? bands : null;
}
self.onmessage = async ({data:m}) => {
  if (m.type === "init") {
    try {
      config = m.config;
      ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      const modelUrl=new URL(config.model_file,self.location.href);
      const response=await fetch(modelUrl);
      if(!response.ok)throw Error(`Model download HTTP ${response.status}: ${modelUrl.href}`);
      const bytes=await response.arrayBuffer();
      const hash=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),x=>x.toString(16).padStart(2,"0")).join("");
      if(hash!==config.model_sha256)throw Error("ONNX model hash mismatch; upload the correct model.");
      session = await ort.InferenceSession.create(bytes, {executionProviders:["wasm"], graphOptimizationLevel:"all"});
      if (!session.inputNames.includes(config.input_name) || !session.outputNames.includes(config.output_name)) throw Error("Model input/output mismatch");
      inputCanvas = new OffscreenCanvas(config.input_size, config.input_size);
      inputCtx = inputCanvas.getContext("2d", {willReadFrequently:true});
      inputBuffer = new Float32Array(config.input_size * config.input_size * 3);
      const warm = new ort.Tensor("float32", inputBuffer, config.input_shape);
      let warmOut;
      try { warmOut = await session.run({[config.input_name]:warm}); }
      finally { warm.dispose(); if(warmOut) Object.values(warmOut).forEach(o=>o.dispose()); }
      self.postMessage({type:"ready"});
    } catch(e) { self.postMessage({type:"fatal", message:String(e.message || e)}); }
    return;
  }
  if(m.type !== "scan") return;
  const bitmap=m.bitmap;
  if(inFlight || !session) { bitmap.close(); self.postMessage({type:"error", id:m.id, message:"Worker not ready or busy"}); return; }
  inFlight=true;
  const t=performance.now();
  try {
    const settings={...config, automatic_recognition_bands:m.mode === "experimental" ? config.experimental_automatic_recognition_bands : config.automatic_recognition_bands};
    const {chosen,passes}=await scanBitmap(bitmap,settings,m.live);
    self.postMessage({type:"result",id:m.id,width:bitmap.width,height:bitmap.height,detections:chosen.detections,decoded:chosen.decoded,pass:chosen.label,pass_count:passes.length,pass_details:passes.map(p=>({pass:p.rotation ? `${p.label} (${Math.abs(p.rotation)}° check)` : p.label,status:p.decoded.status,detections:p.raw.slice(0,30).map(d=>({class:d.class,confidence:d.confidence}))})),worker_ms:performance.now()-t});
  } catch(e) { self.postMessage({type:"error",id:m.id,message:String(e.message || e)}); }
  finally { bitmap.close(); inFlight=false; }
};
