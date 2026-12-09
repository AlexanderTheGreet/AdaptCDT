# Adaptive UV-Space Displacement & Dynamic LOD Engine (Blender 5.3+)

## 1\. Problémafelvetés és Célkitűzés

A klasszikus `Subdivision -> Displacement` munkafolyamat produkciós (különösen építészeti, CAD, non-manifold, triangulált vagy n-gon) hálókon két alapvető okból hatékonytalan:

1. **Egyenletes poligonsűrítés:** A teljesen sík felületeket (pl. téglák lapja) is ugyanúgy felosztja, mint a nagy görbületű éleket (fugák), így a generált geometria 85–95%-a felesleges.  
2. **Topológia-függőség:** A Catmull-Clark és az OpenSubdiv alapú adaptív felosztás szétesik, beszakad vagy torz háromszögeket generál rossz topológiájú (non-manifold, T-junction, n-gon) hálókon.

### Követelmények

* **100% natív Blender 5.3+ kompatibilitás:** A végeredmény tiszta Blender `Mesh` adatblokk és natív Geometry Nodes hálózat, amely az addon és a külső motor nélkül is megnyitható és renderelhető (Cycles, EEVEE, renderfarmok).  
* **Valódi 3D felületképzés:** Valódi sziluett, önárnyékolás és indirekt fényre (GI) adott reakció (a parallax occlusion mapping nem elegendő).  
* **Extrém topológia-tűrés:** Megbízható működés non-manifold, triangulált és n-gon hálókon is.  
* **Szétválasztott, roncsolásmentes (Decoupled) működés:** A külső motor kizárólag az adaptív felszabdalást (CDT) végzi, magát a 3D kidomborítást és a távolságfüggő elhalást a natív Blender végzi – így a mélység utólag is állítható, a LOD-váltás pedig teljesen láthatatlan (seamless).  
* **Adatmegőrzés:** Az eredeti `Object` és `Mesh` adatblokk tulajdonságai (transzformációk, hierarchia, Material Slotok, Custom Properties, animációk) érintetlenül maradnak.

---

## 2\. Kutatási háttér és algoritmikus alapok

A rendszer több, a számítógépes grafikában bizonyított módszer hibridjére épül:

* **Error-Driven Heightfield Triangulation (Terra / Garland–Heckbert, 1995):** Iteratív, hiba-vezérelt pontbeszúrás (Greedy Insertion) és Delaunay-háromszögelés, amely csak oda tesz csúcspontot, ahol a valós magasságmező eltér a poligonális közelítéstől.  
* **Feature-Aligned Remeshing (Constrained Delaunay Triangulation – CDT):** A displacement map éleihez és görbületéhez igazított, kényszerfeltételes háromszögelés UV-térben.  
* **Frekvencia-szétválasztás (Macro Geometry \+ Residual Normal Map):** A makro-részletek valódi 3D geometriává alakulnak, míg a mikro-részletek (pórusok, szemcsék) egy automatikusan generált maradék Normal Map-re kerülnek, amely távolodáskor folyamatosan átúszik a teljes (Full) Normal Map-be.

---

## 3\. Rendszerarchitektúra

A munkafolyamat három fő, egymástól tisztán elválasztott szakaszra oszlik:

```
[Blender Jelenet + Timeline/Kamerák]
                 │
                 ▼
┌────────────────────────────────────────────────────────┐
│ 0. Lépés: Multi-Camera SSE, LOD & Fade Kalkulátor      │ (Python + NumPy)
│  - Pixel-per-Méter (PPM) & Max-Pooling                 │
│  - Fizikai amplitúdó & Grazing-Angle súly              │
│  - Logaritmikus LOD-klaszterezés                       │
│  - Automatikus fade_start és fade_end (méter) számítás │
└────────────────────────────────────────────────────────┘
                 │ (Cél hibahatár ε méterben + Nyersek)
                 ▼
┌────────────────────────────────────────────────────────┐
│ 1. Lépés: UV-Space Adaptive CDT Motor (Sík kimenet)    │ (Rust / C++ natív motor)
│  - Laponkénti (topológia-független) felszabdalás       │
│  - Görbület-vezérelt CDT (nincs 3D eltolás!)           │
│  - disp_mask attribútum generálás (repedésmentes él)   │
│  - Residual & Full Normal Map előállítása              │
└────────────────────────────────────────────────────────┘
                 │ (float32 / int32 bináris pufferek)
                 ▼
┌────────────────────────────────────────────────────────┐
│ 2. Lépés: Natív Blender In-Place & GN Fade Integráció  │ (Blender Python API + GN)
│  - clear_geometry() + foreach_set() + disp_mask        │
│  - Backup *_SOURCE mesh megőrzése                      │
│  - GN: LOD Switch + Set Position (fade_factor * mask)  │
│  - GN -> Shader szinkron: disp_fade attribútum         │
└────────────────────────────────────────────────────────┘
```

---

## 4\. 0\. Lépés: Multi-Kamera & Timeline Screen-Space Error (SSE) Motor

A geometria generálása előtt a rendszer tisztán mátrix-matematikával (renderelés nélkül) végigmegy a timeline összes releváns frame-jén és az összes aktív/kijelölt kamerán (támogatva a multi-camera still és animációs munkafolyamatokat is).

### 4.1. Pixel-per-Méter (PPM) és Max-Pooling

Minden 3D pontra ($P$) és kamerára ($C$) kiszámoljuk, hogy 1 méter hány pixelt foglal el a képernyőn:

$$\text{PPM}(P, C, f) = \frac{F \cdot R_x}{W_s \cdot d}$$

* $F$: kamera gyújtótávolsága (mm)  
* ${W}_{s}$: szenzorszélesség (mm)  
* ${R}_{x}$: render felbontás szélessége (px)  
* $d$: a pont távolsága a kamera síkjától

Több frame vagy több kamera esetén a pont mindig a **maximumát** tartja meg ($\text{PPM}_{\max}$). A kamera látómezején (frustum) kívül eső felületek $0$ (vagy indirekt fény/tükröződés miatt konfigurálható minimális alap) súlyt kapnak.

### 4.2. Fizikai amplitúdó (Kavics vs. Kőfal elv)

A puszta távolság helyett a képernyőtérben megjelenő tényleges kitüremkedést ($D_{\text{px}}$) számoljuk ki az anyag fizikai displacement magassága ($H_{\text{disp}}$, méterben) alapján:
$$D_{\text{px}} = \text{PPM}_{\max} \cdot H_{\text{disp}}$$

* *Példa (20 m távolság, $\text{PPM} = 50\text{ px/m}$):*  
  * **Kavicságy** ($H_{\text{disp}} = 0.01\text{ m}$): $D_{\text{px}} = 0.5\text{ px} \rightarrow$ Nem kap 3D geometriát, elég a Normal Map.
  * **Kőfal** ($H_{\text{disp}} = 0.12\text{ m}$): $D_{\text{px}} = 6.0\text{ px} \rightarrow$ Látható sziluett, megkapja a 3D CDT generálást.

### 4.3. Súrló szög és Kivételkezelés (Tetőcserép-szabály)

A lapos szögben látszó, sziluett-kritikus felületekhez (pl. távoli tetőcserép) két módosító tartozik:

1. **Automatikus Grazing-Angle szorzó:** A kamera nézeti vektora ($V$) és a felület normálisa ($N$) alapján: $$W_{\text{angle}} = 1 + k \cdot (1 - |N \cdot V|)$$  
2. **Manuális Prioritás (`disp_priority`):** Anyagonként vagy objektumonként állítható szorzó (alapértelmezett: `1.0`), illetve opcionális `force_min_detail` felülbírálás.

### 4.4. Cél-hibahatár és Automatikus Elhalási Határok (`fade_start`, `fade_end`)

A 0\. lépés két kritikus paramétercsoportot számol ki:

1. **CDT cél-hibahatár ($\epsilon$, méterben):** $$\epsilon(P) = \frac{\text{Tolerancia}_{\text{px}}}{\text{PPM}_{\max}(P) \cdot W_{\text{angle}} \cdot \text{Priority}}$$  
2. **Automatikus távolság-elhalási határok ($d_{\text{start}}$, $d_{\text{end}}$, méterben):** A képletet távolságra megfordítva az addon minden anyaghoz/objektumhoz automatikusan kiszámolja, hogy hány méternél kezdjen elhalni a 3D kidomborítás (pl. $D_{\text{start}} = 3.0\text{ px}$), és hol simuljon teljesen síkba (pl. $D_{\text{end}} = 1.0\text{ px}$): $$d = \frac{F \cdot R_x \cdot H_{\text{disp}} \cdot \text{Priority}}{W_s \cdot D_{\text{px}}}$$ *(Ha a kamera gyújtótávolsága animált / zoomol, az addon a `fade_start` és `fade_end` értékeket automatikusan kulcskockázza a timeline-on.)*

---

## 5\. Logaritmikus LOD-Klaszterezés és Natív Seamless Váltás

Példányosított (instanced) objektumok (pl. 50 oszlop különböző távolságokban) esetén a rendszer ötvözi a **közös Max-Pool** és az **automatikus szétválasztás** előnyeit.

### 5.1. Logaritmikus LOD-sávok (Bucketing)

A $D_{\text{px}}$ értékek alapján az objektumok diszkrét, logaritmikusan skálázott LOD-szintekbe kerülnek (pl. `max_tiers = 4`):

| LOD szint | Aktiválási küszöb | CDT hibatűrés ($\epsilon$) | Eredmény |
| :---- | :---- | :---- | :---- |
| **LOD 0 (Hero)** | $D_{\text{px}} \ge 12\text{ px}$ | $0.5\text{ px}$ | Teljes, tűéles 3D sziluett és fuga |
| **LOD 1 (Mid)** | $4\text{ px} \le D_{\text{px}} < 12\text{ px}$ | $1.5\text{ px}$ | Közepes sűrűség (\~70% poligon-megtakarítás) |
| **LOD 2 (Far)** | $1.5\text{ px} \le D_{\text{px}} < 4\text{ px}$ | $4.0\text{ px}$ | Csak a legnagyobb makro-kiemelkedések |
| **LOD 3 (Base)** | $D_{\text{px}} < 1.5\text{ px}$ | Nincs CDT | Eredeti alapháló \+ 100% Full Normal Map |

* Csak azok a LOD-szintek generálódnak le, amelyekbe ténylegesen esik legalább egy példány.  
* Egy LOD-csoporton belül a példányok megosztják ugyanazt az 1 darab felszabdalt `Mesh` adatblokkot (közös Max-Pool).

### 5.2. Natív Geometry Nodes Displacement & Seamless Fade (Addon nélkül)

A Blenderben egy közös, natív **Geometry Nodes** modifier (`Adaptive_LOD_Switch`) végzi egyszerre a LOD-váltást és a valós idejű kidomborítást (így **Cycles-ban, EEVEE-ben és viewportban is** azonos sziluettet és árnyékot ad):

1. **LOD-váltás (`Index Switch`):** Animáció esetén a 0\. lépés előre beleégeti (bake) a frame-enkénti LOD-indexet *Constant* interpolációjú kulcskockákként (15–20%-os hiszterézis sávval a villódzás ellen). Statikus jelenetnél a modifier csak a displacementet végzi.  
2. **Per-Vertex Távolság-elhalás (`fade_factor`):**  
   * A GN kiolvassa az `Active Camera` pozícióját és kiszámolja a távolságot minden egyes vertexhez.  
   * Egy `Map Range` (Smooth Step, Clamped) node a kiegészítő által szolgáltatott `fade_start` és `fade_end` értékek alapján `1.0` (közel) és `0.0` (távol) közé képezi le a távolságot.  
   * Egy opcionális `Min_Fade_Floor` bemenet (alapértelmezetten `0.0`) lehetővé teszi, hogy a tükörben vagy üvegfelületen látszó, kamera mögötti hero objektumok se laposodjanak el teljesen.  
3. **3D Kidomborítás (`Set Position`):** $$\text{Offset} = N \cdot \text{Map}_{\text{disp}} \cdot \text{Strength} \cdot \text{fade\_factor} \cdot \text{disp\_mask}$$  
4. **Egyetlen igazságforrás (GN $\rightarrow$ Shader szinkron):**  
   * A Geometry Nodes elmenti a kiszámolt `fade_factor` értéket egy `disp_fade` nevű Point attribútumba (`Store Named Attribute`).  
   * A **Shaderben** egyetlen `Attribute` (`disp_fade`) node vezérli a `Mix` node-ot:  
     * `disp_fade = 1.0`: **100% Residual Normal Map** (a makro-formát a 3D geometria adja).  
     * `disp_fade = 0.0`: **100% Full Normal Map** (a makro- és mikro-formát is a shader adja).  
   * Mire a geometria eléri a `LOD 2` $\rightarrow$ `LOD 3` váltást, a 3D eltolás már `0.0`, a normal map pedig 100%-ban átúszott — **a váltás fizikailag láthatatlan (zero pop-in)**.

---

## 6\. 1\. Lépés: UV-Space Adaptive CDT Motor (Sík kimenet)

A külső feldolgozómotor kizárólag a topológia optimalizálásáért felel, a csúcspontokat az eredeti alapfelületen hagyja:

1. **Topológia-független feldolgozás:** A motor **laponként** (vagy összefüggő sík lapcsoportokon) dolgozik 2D UV-térben, így teljesen immunis a non-manifold élekre, T-junctionökre és n-gonokra.  
2. **Frekvencia-szétválasztás:** Gauss-szűréssel kettéválasztja a displacement map-et a CDT-t vezérlő *Macro* rétegre, és legenerálja a shaderhez szükséges **Residual Normal Map** és **Full Normal Map** textúrákat.  
3. **Görbület-vezérelt CDT (UV-térben):** A Macro réteg második deriváltja (Laplacian/görbület) és a 0\. lépésből kapott $\epsilon$ hibahatár alapján csak a görbült/éles részekre szór pontokat, majd **Constrained Delaunay Triangulation** algoritmust futtat a lap eredeti UV-kontúrján belül.  
4. **Repedésmentes peremillesztés és `disp_mask` attribútum:**  
   * A szomszédos (akár össze nem kötött) lapok közös 3D élein determinisztikus lépésközzel mintavételez, hogy ne nyíljon rés.  
   * Az éles (pl. 90°-os) sarkoknál és nyitott non-manifold éleknél a motor kiszámol egy **`disp_mask`** `float` attribútumot (`0.0` a sarokélen, sima átmenettel `1.0` a felület belsejében), amelyet a Blender Geometry Nodes használ a repedésmentes eltoláshoz.  
5. **3D visszavetítés:** Az új UV-pontok baricentrikus koordinátákkal visszakerülnek az eredeti 3D síkra, és tömörített bináris tömbként (`verts`, `loops`, `polys`, `uvs`, `disp_mask`) visszatérnek Blenderbe.

---

## 7\. 2\. Lépés: Adatmegőrző Blender Integráció

### 7.1. In-Place Mesh Csere

Az `Object` és a `Mesh` adatblokk keretének (Material Slotok, Custom Properties, nevek, hivatkozások) 100%-os megőrzése érdekében a meglévő `bpy.types.Mesh` geometriája cserélődik ki C-sebességgel:

```py
mesh = obj.data
mesh.clear_geometry()

mesh.vertices.add(num_verts)
mesh.vertices.foreach_set("co", verts_flat_array)

mesh.loops.add(num_loops)
mesh.loops.foreach_set("vertex_index", loop_verts_array)

mesh.polygons.add(num_polys)
mesh.polygons.foreach_set("loop_start", poly_starts_array)
mesh.polygons.foreach_set("loop_total", poly_totals_array)
mesh.polygons.foreach_set("material_index", poly_mat_indices_array)

uv_layer = mesh.uv_layers.new(name=orig_uv_name)
uv_layer.data.foreach_set("uv", uvs_flat_array)

# Repedésmentes sarkok maszkjának visszaírása
mask_attr = mesh.attributes.new(name="disp_mask", type='FLOAT', domain='POINT')
mask_attr.data.foreach_set("value", disp_mask_array)

mesh.update()
```

### 7.2. Roncsolásmentes (Non-Destructive) Adatstruktúra

Ha a kameraút vagy a jelenet megváltozik, a rendszer mindig az érintetlen alaphálóból számol újra:

* `ObjName_SOURCE` (`use_fake_user = True`, rejtett backup): Az eredeti, érintetlen alapháló, egy `PointerProperty`\-vel az objektumhoz kötve.  
* `ObjName_LOD0`, `ObjName_LOD1`, `ObjName_LOD2`: A legenerált, sík, adaptívan felszabdalt CDT mesh adatblokkok (`disp_mask` attribútummal).

---

## 8\. Javasolt Technológiai Stack

* **Külső geometria-motor:** **Rust** (ajánlott) vagy C++  
  * `spade`: Villámgyors 2D Constrained Delaunay Triangulation (CDT).  
  * `rayon`: Automatikus többmagos párhuzamosítás laponként és objektumonként.  
  * `image`: Nagy sebességű 16/32-bites displacement map olvasás, Residual és Full Normal Map generálás.  
* **Blender – Motor híd:** **PyO3** (natív Python C-extensionként fordított Rust modul, nulla fájl I/O overhead) vagy memórián/pipe-on kommunikáló könnyű CLI bináris.  
* **Blender Addon:** Python 3.11+ (`bpy`, `numpy` a 0\. lépés vektorizált SSE és `fade_start`/`fade_end` számításaihoz).