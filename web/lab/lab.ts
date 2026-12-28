import * as T from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { bearing, white, red, windmillParts, windmillState, placements } from './windmill';

type Variant = [string, number, 'model' | 'missing' | 'hidden'];
type Point = [number, number, number];
type Face = {u0:number; v0:number; u1:number; v1:number; tint:boolean};
type Cuboid = {from:Point; to:Point; faces:(Face|null)[]; rot_axis:number; rot_angle:number; rot_origin:Point};
type Triangle = {pos:[Point,Point,Point]; uv:[[number,number],[number,number],[number,number]]; tex_id:number; tint:boolean; cull_face:number; normal_axis:number; normal_positive:boolean};
type Model = {cuboids:Cuboid[]; triangles?:Triangle[]; tint:string; pass:string};
const byId = (id:string) => document.getElementById(id)!;
const select = (id:string) => byId(id) as HTMLSelectElement;
const list = select('blocks'), mod = select('mod'), status = select('status'), variant = select('variant');
const search = byId('search') as HTMLInputElement;
const prev = byId('prev') as HTMLButtonElement, next = byId('next') as HTMLButtonElement;
const notice = byId('notice'), canvas = document.querySelector('canvas')!;
const assembly = '/assembly/windmill';
const nameOf = (id:string) => id.slice(id.indexOf(':')+1).replaceAll('_',' ').replace(/\b\w/g,c=>c.toUpperCase());
const scene = new T.Scene(), group = new T.Group();
const camera = new T.PerspectiveCamera(35,1,0.005,500);
const controls = new OrbitControls(camera, canvas);
controls.enablePan = false;
const light = new T.DirectionalLight(0xffffff, 2.1);
light.position.set(4,8,5);
scene.add(group, new T.HemisphereLight(0xffffff,0xd5deff,1.9), light);
let renderer:T.WebGPURenderer, atlas:T.Texture, radius = 1, generation = 0;
let catalog:Record<string,Variant[]>;
let active = '';
const render = () => renderer.render(scene,camera);
function reset() {
  const distance = radius * 1.07 / Math.sin(camera.fov * Math.PI / 360) / Math.min(1,camera.aspect);
  camera.position.set(active ? 1 : .4, active ? .7 : .25, 1.55).setLength(distance);
  controls.minDistance = radius * .25;
  controls.maxDistance = distance * 4;
  controls.update();
  render();
}
function resize() {
  camera.aspect = canvas.clientWidth / Math.max(1,canvas.clientHeight);
  camera.updateProjectionMatrix();
  renderer.setSize(canvas.clientWidth,canvas.clientHeight,false);
  reset();
}
function modelObject(model:Model) {
  const object = new T.Group();
  const material = new T.MeshLambertMaterial({map:atlas,side:T.DoubleSide,vertexColors:true,alphaTest:.1,transparent:model.pass.toLowerCase()==='translucent'});
  for (const c of model.cuboids) {
    const from = new T.Vector3(...c.from), to = new T.Vector3(...c.to);
    const size = to.clone().sub(from);
    const geometry = new T.BoxGeometry(1,1,1);
    geometry.scale(size.x,size.y,size.z);
    const uv = geometry.getAttribute('uv'), index = geometry.getIndex()!;
    const triangles:number[] = [], colors:number[] = [];
    // BoxGeometry orders sides +X, -X, +Y, -Y, +Z, -Z; the atlas starts with down/up.
    [5,4,1,0,3,2].forEach((faceIndex,side)=>{
      const face = c.faces[faceIndex];
      const tint = face?.tint ? new T.Color(/water/i.test(model.tint) ? 0x438ae0 : 0x91bd59) : new T.Color(0xffffff);
      for (let i=side*4;i<side*4+4;i++) {
        colors.push(tint.r,tint.g,tint.b);
        if (face) uv.setXY(i,uv.getX(i) ? face.u1 : face.u0, uv.getY(i) ? face.v0 : face.v1);
      }
      if (face) for(let i=side*6;i<side*6+6;i++) triangles.push(index.getX(i));
    });
    geometry.clearGroups();
    geometry.setIndex(triangles);
    geometry.setAttribute('color',new T.Float32BufferAttribute(colors,3));
    const origin = new T.Vector3(...c.rot_origin);
    const center = from.lerp(to,.5).sub(origin);
    geometry.translate(center.x,center.y,center.z);
    const mesh = new T.Mesh(geometry, material);
    mesh.position.copy(origin).subScalar(.5);
    if (c.rot_axis) mesh.rotation.setFromVector3(new T.Vector3().setComponent(c.rot_axis-1,c.rot_angle*Math.PI/180));
    object.add(mesh);
  }
  if (model.triangles?.length) {
    const position:number[] = [], uv:number[] = [], colors:number[] = [];
    for (const t of model.triangles) {
      const tint = t.tint ? new T.Color(/water/i.test(model.tint) ? 0x438ae0 : 0x91bd59) : new T.Color(0xffffff);
      for (let i = 0; i < 3; i++) { position.push(...t.pos[i]!); uv.push(...t.uv[i]!); colors.push(tint.r,tint.g,tint.b); }
    }
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position',new T.Float32BufferAttribute(position,3));
    geometry.setAttribute('uv',new T.Float32BufferAttribute(uv,2));
    geometry.setAttribute('color',new T.Float32BufferAttribute(colors,3));
    geometry.computeVertexNormals();
    const mesh = new T.Mesh(geometry, material);
    object.add(mesh);
  }
  return object;
}
function clearScene() {
  const materials = new Set<T.Material>(), geometries = new Set<T.BufferGeometry>();
  group.traverse(obj=>{ if(obj instanceof T.Mesh){materials.add(obj.material); geometries.add(obj.geometry);} });
  for(const item of [...materials,...geometries]) item.dispose();
  group.clear();
  group.position.setScalar(0);
}
async function load(id:number,signal:AbortSignal):Promise<Model> {
  const response = await fetch(`/api/model/${id}`,{signal});
  if (!response.ok) throw new Error(`Model ${id}: HTTP ${response.status}`);
  return response.json();
}
function assemble(data:Model[]) {
  const parts:Record<string,T.Group> = {};
  windmillParts.forEach((id,i)=>{ parts[id] = modelObject(data[i]!); });
  for (const {id,x,y,rotationZ} of placements) {
    const part = parts[id]!.clone();
    part.position.set(x,y,0);
    part.rotation.z = rotationZ;
    group.add(part);
  }
}
function steps() {
  prev.disabled = list.selectedIndex <= 0;
  next.disabled = list.selectedIndex+1 >= list.length;
}
let pending:AbortController | undefined;
async function show(id:string, n=0) {
  pending?.abort();
  pending = new AbortController();
  const {signal} = pending;
  const version = ++generation;
  active = id;
  list.value = id;
  steps();
  const variants = catalog[id] ?? [];
  if (!variants[n]) n = 0;
  variant.replaceChildren(...variants.map(([state],i)=>new Option(state.replaceAll(',',', ')||'Standar',String(i))));
  variant.selectedIndex = n;
  byId('variant-label').hidden = !id;
  byId('name').textContent = id ? nameOf(id) : 'Kincir angin';
  document.title = `${byId('name').textContent} · Block Lab`;
  byId('id').textContent = id || 'Create · 33 blok';
  const parts = byId('parts');
  parts.replaceChildren();
  const desc = byId('description'), legend = byId('legend');
  const item = variants[n];
  if (item) {
    legend.textContent = {model:'Model termuat',missing:'Model pengganti',hidden:'Blok tak terlihat'}[item[2]];
    desc.textContent = item[2] === 'missing' ? 'Model tidak ditemukan. Batu kecil di sini adalah pengganti, bukan tekstur asli.' : item[2] === 'hidden' ? 'Blok teknis ini tidak memiliki permukaan yang terlihat.' : `${id.split(':')[0]} · ${variants.length} varian · Model #${item[1]}`;
    if (id === bearing) desc.textContent += ' · Poros yang menghubungkan layar kincir dengan mesin.';
    if (/^create:.*fluid_pipe$/.test(id)) desc.textContent += ' · Bentuk statis pendekatan.';
    if (id.startsWith('universal_graves:') && item[2]==='model') desc.textContent += ' · Contoh kepala standar, tanpa data pemain.';
    if (id.startsWith('travelersbackpack:') && !id.endsWith('sleeping_bag')) desc.textContent += ' · Rakitan statis dengan kantong tidur merah.';
    if (id.endsWith('_connecting')) desc.textContent += ' · Tekstur tunggal tanpa sambungan tetangga.';
  } else {
    legend.textContent = 'Rakitan contoh · Create';
    desc.textContent = 'Empat bilah mengelilingi satu poros. Pilih komponen untuk melihat bloknya secara terpisah.';
    for (const [part,label] of [[bearing,'1 poros'],[white,'20 layar putih'],[red,'12 layar merah']] as const) {
      const a = document.createElement('a'); a.href = `/block/${part}?state=facing=south`; a.textContent = label; parts.append(a);
    }
  }
  clearScene();render();
  notice.hidden = false; notice.textContent = 'Memuat model…';
  if (item?.[2]==='hidden') {notice.textContent='Tanpa geometri';return;}
  try {
    if (item) {
      const model = await load(item[1],signal);
      if (version !== generation) return;
      group.add(modelObject(model));
      if(item[2]==='model') desc.textContent += ` · ${model.cuboids.length} bagian` + (model.triangles?.length ? ` · mesh ${model.triangles.length} segitiga` : '');
    } else {
      const data = await Promise.all(windmillParts.map(key=>{
        const part = catalog[key]?.find(([state])=>state===windmillState);
        if (!part || part[2]!=='model') throw new Error(`Komponen ${key} tidak tersedia`);
        return load(part[1],signal);
      }));
      if (version !== generation) return;
      assemble(data);
    }
    const bounds = new T.Box3().setFromObject(group,true);
    if (bounds.isEmpty()) throw new Error('Tidak ada geometri');
    group.position.copy(bounds.getCenter(new T.Vector3())).negate();
    radius = id ? Math.max(.1,bounds.getSize(new T.Vector3()).length()/2) : 5.1;
    reset();notice.hidden = true;
  } catch (e) { if (!signal.aborted) notice.textContent = String(e); }
}
function navigate(id:string,n:number) {
  const state = catalog[id]?.[n]?.[0];
  history.replaceState(null,'',id ? `/block/${id}`+(state ? `?${new URLSearchParams({state})}` : '') : assembly);
  void show(id,n);
}
function filter() {
  const query = search.value.trim().toLowerCase().replaceAll(' ','_');
  const q = query === 'kincir_angin' ? 'windmill' : query === 'kincir_air' ? 'water_wheel' : query;
  const ids = Object.keys(catalog).filter(id=>id.includes(q) && (!mod.value || id.startsWith(mod.value+':')) &&
    (!status.value || catalog[id]!.some(v=>v[2]===status.value)));
  list.replaceChildren(...ids.map(id=>new Option(nameOf(id)+(mod.value?'':` · ${id.split(':')[0]}`),id)));
  list.value = active;
  byId('result').textContent = ids.length ? `${ids.length.toLocaleString('id')} blok` : 'Tidak ada blok yang cocok';
  steps();
}
function choose() {
  const variants = catalog[list.value]!;
  const first = variants.findIndex(v=>v[2]===(status.value||'model'));
  navigate(list.value,Math.max(0,first));
}
async function start() {
  const params = new URLSearchParams(location.search);
  const snapshot = params.get('snapshot') === '1';
  if (snapshot) document.body.classList.add('snapshot');
  const response = await fetch('/api/blocks');
  if (!response.ok) throw new Error('Katalog tidak tersedia');
  catalog = await response.json();
  renderer = new T.WebGPURenderer({canvas,alpha:true,antialias:true});
  await renderer.init();
  renderer.setPixelRatio(Math.min(devicePixelRatio,2));
  atlas = await new T.TextureLoader().loadAsync('/atlas.webp');
  atlas.colorSpace = T.SRGBColorSpace;atlas.flipY = false;
  atlas.magFilter = atlas.minFilter = T.NearestFilter; atlas.generateMipmaps = false;
  controls.addEventListener('change',render);
  new ResizeObserver(resize).observe(canvas);
  resize();
  byId('reset').onclick = reset;
  canvas.onkeydown = e=>{
    const p = new T.Spherical().setFromVector3(camera.position);
    switch(e.key) {
      case 'ArrowUp': p.phi -= .15;break;
      case 'ArrowDown': p.phi += .15;break;
      case 'ArrowLeft': p.theta -= .15;break;
      case 'ArrowRight': p.theta += .15;break;
      case '+': case '=': p.radius *= .85;break;
      case '-': p.radius /= .85;break;
      default:return;
    }
    e.preventDefault(); camera.position.setFromSpherical(p.makeSafe());controls.update();
  };
  for (const ns of new Set(Object.keys(catalog).map(id=>id.split(':')[0]!))) mod.add(new Option(ns,ns));
  search.oninput = mod.onchange = status.onchange = filter;
  list.onchange = choose;
  search.onkeydown = e=>{
    if (e.key==='Enter' && list.length) { list.selectedIndex=0; choose(); }
  };
  prev.onclick = ()=>{list.selectedIndex--;choose();};
  next.onclick = ()=>{list.selectedIndex++;choose();};
  variant.onchange = ()=>navigate(active,variant.selectedIndex);
  if (!snapshot) filter();
  const id = location.pathname.startsWith('/block/') ? location.pathname.slice(7) : '';
  const state = params.get('state');
  const n = catalog[id]?.findIndex(v=>state ? v[0]===state : v[2]==='model') ?? 0;
  await show(id,Math.max(0,n));
}
start().catch(e=>{notice.hidden = false;notice.textContent=`Gagal memuat Block Lab. Gunakan WebGPU atau WebGL2. ${e}`;});
