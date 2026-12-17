/* Run against a local Firefox WebDriver BiDi session opened with --remote-debugging-port. */
import assert from "node:assert/strict";
import {writeFileSync} from "node:fs";
import {resolve} from "node:path";
import {pathToFileURL} from "node:url";

const [port, folder, screenshot] = process.argv.slice(2);
const socket = new WebSocket("ws://127.0.0.1:" + port + "/session");
const pending = new Map(), errors = [], requests = [];
let id = 0;
const open = new Promise((ok, fail) => {
    socket.addEventListener("open", ok);
    socket.addEventListener("error", fail);
});
socket.addEventListener("message", event => {
    const message = JSON.parse(event.data), listener = pending.get(message.id);
    if (message.method === "log.entryAdded" && message.params.level === "error") errors.push(message.params.text);
    if (message.method === "network.beforeRequestSent") {
        const url = message.params.request.url;
        if (/^https?:/.test(url)) requests.push(url);
    }
    if (!listener) return;
    pending.delete(message.id);
    if (message.error) listener.reject(Error(JSON.stringify(message)));
    else listener.resolve(message.result);
});
function command(method, params = {}) {
    return new Promise((ok, fail) => {
        pending.set(++id, {resolve: ok, reject: fail});
        socket.send(JSON.stringify({id, method, params}));
    });
}

const slugs = ["hammer", "push-wall", "faucet-close", "push-back", "stick-pull"];
await open;
try {
    const session = await command("session.new", {capabilities: {}});
    const {contexts:[{context}]} = await command("browsingContext.getTree");
    await command("session.subscribe", {events: ["log.entryAdded", "network.beforeRequestSent"], contexts: [context]});
    await command("browsingContext.setViewport", {context, viewport: {width: 1310, height: 1000}});
    const navigate = name => command("browsingContext.navigate", {context,
        url: pathToFileURL(resolve(folder, name)).href, wait: "complete"});
    async function evaluate(expression) {
        const out = await command("script.evaluate", {target: {context}, awaitPromise: true, expression});
        if (out.type !== "success") throw Error(JSON.stringify(out.exceptionDetails));
        return out.result.value;
    }

    console.log("Firefox", session.capabilities.browserVersion);
    await navigate("index.html");
    assert.deepEqual(JSON.parse(await evaluate(
        'JSON.stringify([...document.querySelectorAll("main li a")].map(a=>a.getAttribute("href")))' )),
    slugs.map(slug => slug + ".html"));

    for (const slug of slugs) {
        await navigate(slug + ".html");
        const report = await evaluate(`(async () => {
            await queue;
            const check = (v, msg) => { if (!v) throw Error(msg + " | " + byId("message").textContent); };
            const wait = ms => new Promise(ok => setTimeout(ok, ms));
            const send = (el, event = "change") => el.dispatchEvent(new Event(event, {bubbles:true}));
            const choose = async (id, value) => { byId(id).value = value; send(byId(id)); await queue; };
            const slide = async t => { slider.value = t; send(slider, "input"); await queue; };
            const equal = (a,b) => JSON.stringify(a) === JSON.stringify(b);
            const first = (role, n = 0) => world.data.find(t => t.meta[0] === role && t.meta[1] === n && !t.meta[2]);
            const point = (trace, at) => [trace.x[at], trace.y[at], trace.z[at]];
            check(!controls.disabled && webgl && world.querySelector("canvas") && chart.querySelector(".cartesianlayer"), "3D and time plots");
            check(episode.length === 12 && draw.length === 4 && slider.min === "0" && slider.max === "199", "selector limits");
            check(data.panels.includes("goal") && data.panels.includes("residual") && data.panels.includes("aperture"), "time panels");
            check((byId("metrics").rows.length >= 13) && data.entities.every((_, i) => first("Spline",i)), "metrics and objects");
            const initial = first("Residual-guided").x[0];
            await choose("lambda", "0");
            check(first("Residual-guided").x[0] !== initial, "lambda changes positions");
            await choose("beta", "0");
            check(equal(first("Residual-guided").x,first("Raw").x), "zero regularization displays Raw");
            const noFit = byId("metrics").innerText;
            await choose("beta", "100");
            check(first("Residual-guided").x[0] !== first("Raw").x[0] && byId("metrics").innerText !== noFit,
                "beta changes positions and selected metrics");
            for (let k=0; k<25; k++) {
                const grid = await decodeSweep(k);
                check(grid.length === 48*200*10 && Number.isFinite(grid[grid.length-1]), "embedded grid " + k);
            }
            await choose("lambda", "10");
            await choose("beta", "10");
            await choose("episode", "11");
            await choose("draw", data.episodes[11].groups[3]);
            check(state.e === 11 && state.g === data.episodes[11].groups[3] && step === 0, "episode and independent draw");
            check(equal(point(world.data[0],0),data.episodes[11].goal), "matched goal marker");
            check(equal(point(first("Raw"),0),model.Raw.xyz[0][0]), "selected raw trajectory");
            await slide(73);
            check(step === 73 && chart.layout.shapes.every(s=>s.x0 === 73 && s.x1 === 73), "slider and panel cursors");
            check(equal(point(first("original"),0),state.prev.xyz[0][73]) &&
                  equal(point(first("original"),1),model.Raw.xyz[0][73]), "original vector");
            check(equal(point(first("fitted"),0),model["Residual-guided"].xyz[0][72]) &&
                  equal(point(first("fitted"),1),model["Residual-guided"].xyz[0][73]), "fitted vector");
            check(Math.abs(model.Raw.within[0][73] - model.Raw.cross[0][73]) > 1e-8, "residual and adjacent motion differ");
            for (const key of [...methods, ...data.entities.map((_, i) => String(i)), "original","fitted","markers"]) {
                const matched = t => t.meta[0] === key || String(t.meta[1]) === key || t.meta[2] === key;
                checks[key].click(); await queue;
                check(world.data.filter(matched).length && [world,chart].every(g=>g.data.filter(matched).every(t=>!t.visible)),
                      "independent visibility " + key);
                checks[key].click(); await queue;
            }
            await choose("metric-entity", "Aperture");
            check(byId("metric-units").textContent.includes("fraction"), "metric selector");
            byId("play").click();
            for(let i=0;i<80 && step<75;i++) await wait(50);
            check(step>=75,"play advances");
            byId("pause").click(); await queue;
            const paused=step;
            await wait(160);
            check(!playing && step === paused,"pause holds the frame");
            await slide(198);
            byId("play").click();
            for(let i=0;i<80 && playing;i++) await wait(50);
            check(!playing && step === 199 && slider.value === "199", "end playback");
            chart.emit("plotly_click", {points:[{x:81}]}); await queue;
            check(step===81 && chart.layout.shapes.every(s=>s.x0===81), "click plot to seek");
            const modes = [...world.querySelectorAll(".modebar-btn")].map(el=>el.getAttribute("data-title"));
            check(modes.some(x=>x?.includes("Zoom")) && modes.some(x=>x?.includes("Pan")) &&
                  modes.some(x=>x?.includes("Orbit")), "orbit, pan, zoom modes");
            const camera = {x:1.75,y:-.88,z:.72};
            await Plotly.relayout(world, {"scene.camera.eye":camera});
            await slide(95);
            check(equal(world._fullLayout.scene.camera.eye,camera), "3D camera survives seek");
            check(byId("message").hidden, "no viewer errors");
            return JSON.stringify({slug: data.slug, grid:25, episodes:episode.length,
                groups:data.episodes.flatMap(e=>e.groups).length, panels:data.panels.length, webgl, plotly:Plotly.version});
        })()`);
        console.log(report);
        if (slug === "hammer") {
            const [x,y] = JSON.parse(await evaluate(`(() => {
                const r=world.getBoundingClientRect();
                return JSON.stringify([Math.round(r.x+r.width*.5), Math.round(r.y+r.height*.5)]);
            })()`));
            const camera = () => evaluate("JSON.stringify(world._fullLayout.scene.camera)");
            const drag = () => command("input.performActions", {context, actions:[{
                type:"pointer", id:"mouse", parameters:{pointerType:"mouse"}, actions:[
                    {type:"pointerMove", x, y}, {type:"pointerDown", button:0},
                    {type:"pointerMove", x:x+90, y:y+50, duration:150}, {type:"pointerUp", button:0},
                ],
            }]});
            let before = await camera();
            await drag();
            assert.notEqual(await camera(), before, "orbit drag moved the camera");
            await evaluate('([...world.querySelectorAll(".modebar-btn")].find(el=>el.dataset.title?.includes("Pan"))).click()');
            before = await camera();
            await drag();
            assert.notEqual(await camera(), before, "pan drag moved the camera");
            before = await camera();
            await command("input.performActions", {context, actions:[{type:"wheel", id:"wheel", actions:[
                {type:"scroll", x, y, deltaX:0, deltaY:-180, duration:150},
            ]}]});
            assert.notEqual(await camera(), before, "wheel zoom moved the camera");
            console.log("Hammer orbit, pan and wheel zoom gestures passed.");
            if (screenshot) {
                const shot = await command("browsingContext.captureScreenshot", {context, origin:"viewport", format:{type:"image/png"}});
                writeFileSync(screenshot, Buffer.from(shot.data, "base64"));
            }
        }
    }
    assert.deepEqual(requests, [], "pages made an HTTP(S) request");
    assert.deepEqual(errors, [], "browser reported errors");
    console.log("All task pages passed without HTTP(S) requests or browser errors.");
    await command("session.end");
} finally {
    socket.close();
}
