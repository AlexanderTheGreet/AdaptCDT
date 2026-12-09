# UV-Space Adaptive CDT Motor – Implementációs Specifikáció

Ez a dokumentum a **Blender 5.3+ Adaptive UV-Space Displacement & Dynamic LOD Engine** projekt külső geometria-feldolgozó motorjának részletes, implementációra kész technikai specifikációja. A motor kizárólag a háló **adaptív, sík felszabdalásáért (CDT)** és a `disp_mask` attribútum előállításáért felel; magát a 3D kidomborítást és a távolságfüggő elhalást a natív Blender Geometry Nodes végzi.

---

## 1\. Ajánlott Technológiai Stack (Rust)

A motor egy **PyO3** alapú natív Python C-extensionként (`.pyd` / `.so`) fordul, amely `rust-numpy` segítségével **zero-copy** módon veszi át és adja vissza a tömböket a Blendernek.

* **`spade`**: Constrained Delaunay Triangulation (CDT) 2D-ben. Stabil, gyors, támogatja a kényszeréleket (`add_constraint_edge`) és a pont-lokalizációt.  
* **`earcutr`**: Gyors, robusztus 2D poligon-háromszögelés a bemeneti n-gonok előfeldolgozásához.  
* **`glam`**: SIMD-gyorsított `Vec2`, `Vec3` vektor- és mátrixműveletek.  
* **`rayon`**: Adatpárhuzamosítás (a lapok feldolgozása 100%-ban független, lineárisan skálázódik minden CPU-magra).  
* **`image` \+ `exr`**: 8-bit, 16-bit PNG/TIFF és 32-bit float EXR displacement map-ek beolvasása.  
* **`pyo3` \+ `numpy`**: Blender Python híd.

---

## 2\. I/O Kontraktus (Bemenet és Kimenet)

### Bemenet (Blender $\rightarrow$ Rust)

A motor **nem kap topológiai gráfot** (BMesh-t), kizárólag nyers, lapított `numpy` tömböket:

* `positions`: `float32[N, 3]` – 3D vertex koordináták (object space).  
* `normals`: `float32[N, 3]` – Vertex (vagy loop) normálvektorok.  
* `loop_verts`: `uint32[L]` – A loopokhoz tartozó vertex indexek.  
* `loop_uvs`: `float32[L, 2]` – A loopokhoz tartozó UV koordináták.  
* `poly_starts`: `uint32[P]` és `poly_totals`: `uint32[P]` – Lapok határai a loop tömbben.  
* `poly_mat_ids`: `uint16[P]` – Anyag index laponként.  
* `vert_epsilon`: `float32[N]` – A 0\. lépésből érkező megengedett geometriai hiba **méterben** ($\epsilon$).  
* `disp_map`: 2D `float32` tömb (`[H, W]`, $0.0\text{–}1.0$ tartományba normalizálva) \+ `disp_height_m` (fizikai magasság méterben) \+ `midlevel` ($0.5$).  
* `params`:  
  * `min_edge_len_m`: alsó korlát méterben (pl. $0.002\text{ m}$).  
  * `corner_angle_deg`: éles sarok küszöbérték (pl. $4{5}^{\circ }$).  
  * `mask_falloff_m`: sarok-elhalás távolsága méterben.  
  * `max_verts_per_face`: biztonsági limit laponként (pl. $4096$).  
  * `max_total_verts`: globális memóriakorlát.

### Kimenet (Rust $\rightarrow$ Blender)

* `out_positions`: `float32[M, 3]` – **Sík** (még el nem tolt\!) 3D koordináták.  
* `out_loop_verts`: `uint32[K]` – Háromszögek vertex indexei ($K = 3 \cdot \text{num\_tris}$).  
* `out_loop_uvs`: `float32[K, 2]` – Interpolált UV-k.  
* `out_poly_mat_ids`: `uint16[num_tris]` – Megőrzött anyag indexek.  
* `out_disp_mask`: `float32[M]` – $0.0\text{–}1.0$ maszk a repedésmentes sarkokhoz és élekhez.  
* *(Opcionális kimenet)*: `residual_normal_map` (`uint8[H, W, 3]`) – A frekvencia-szétválasztásból maradó mikro-normal map.

---

## 3\. A Motor 6 Lépéses Feldolgozási Csővezetéke (Pipeline)

### 1\. Lépés: Képelemzés és Fontossági Térkép (Image Analysis)

Mielőtt a geometriához nyúlna, a motor egyszer, párhuzamosítva feldolgozza a `disp_map`\-et:

1. **Frekvencia-szétválasztás (Macro vs. Micro):**  
   * Egy elválasztható (separable) 2D Gauss-szűrővel (pl. $\sigma = 1.5\text{–}2.0\text{ px}$) kisimítja a képet $\rightarrow$ ez lesz a **`macro_disp`** (ebből készül a geometria).  
   * A különbség (`raw_disp - macro_disp`) adja a **`micro_disp`** réteget, amiből egy egyszerű $3\times 3$ Sobel-operátorral előállítható a **Residual Normal Map**.  
2. **Görbület / Fontossági térkép (`importance_map`):**  
   * A `macro_disp`\-en lefuttat egy **Laplacian-szűrőt** (második derivált: ${\nabla }^{2}f$) \+ opcionálisan egy **Sobel-gradienst** a kemény élekhez (pl. téglafuga).  
   * Az eredményt normalizálja ($0.0$ \= teljesen sík fennsík, $1.0$ \= éles törés/fuga).  
3. **Mipmap / Integral Image (Summed Area Table):**  
   * A `macro_disp` és az `importance_map` fölé épít egy **Summed Area Table (SAT)**\-et vagy gyors mipmap piramist. Ez lehetővé teszi, hogy bármelyik háromszög belső hibáját $O(1)$ vagy néhány mintavétellel kiértékelje.  
   * *UV Tiling szabály:* Minden textúra-mintavételezésnél `u.rem_euclid(1.0)` és `v.rem_euclid(1.0)` bilineáris interpolációt kell használni, így a negatív vagy $[0,1]$\-en kívüli UV-k (csempézés) hibátlanul működnek.

---

### 2\. Lépés: N-gon Előfeldolgozás és Kanonikus Él-térkép (Topology-Agnostic)

A non-manifold és n-gon bemeneteket a motor itt teszi kezelhetővé:

1. **N-gonok felbontása (`earcutr`):**  
   * Minden 3-nál több oldalú lapot (`poly_total > 3`) levetít a saját átlagos normálvektorára merőleges 2D síkra, és az `earcutr` segítségével belső háromszögekre bontja.  
   * *Fontos:* Minden új al-háromszög megőrzi az eredeti lap `mat_id`\-jét és pontos 3D \+ UV csúcspontjait. Innentől a motor kizárólag **háromszögekkel** dolgozik.  
2. **Kanonikus Él-térkép (Canonical Edge Map):**  
   * Mivel a háló lehet non-manifold vagy szétvágott (split edges), az éleket nem index, hanem **kvantált 3D pozíció** alapján azonosítjuk: egy él kulcsa `(quantize(pos_A), quantize(pos_B))` rendezve (pl. $0.1\text{ mm}$ rácsra kerekítve).  
   * Minden egyedi 3D élhez feljegyezzük a rajta osztozó lapok normálvektorait.

---

### 3\. Lépés: Perem-analízis, `disp_mask` és Vízhatlan 1D Él-mintavételezés

Ez a lépés garantálja, hogy a non-manifold geometria **ne szakadjon szét** eltoláskor.

1. **Élek osztályozása (Boundary / Sharp / Smooth):**  
   * **Open / Non-manifold él:** Ha az élhez $1$ vagy $>2$ lap tartozik $\rightarrow$ **Lock (rögzített perem)**.  
   * **Sharp Corner (Sarok):** Ha pontosan $2$ lap tartozik hozzá, de a normálvektoraik szöge nagyobb, mint `corner_angle_deg` (pl. $4{5}^{\circ }$) $\rightarrow$ **Lock (rögzített sarok)**.  
   * **Smooth / Coplanar él:** Ha $2$ lap tartozik hozzá és a szögük kisebb, mint `corner_angle_deg` $\rightarrow$ **Szabadon eltolható, de szinkronizált él**.  
2. **Determinisztikus 1D Él-felosztás (Watertight Seams):**  
   * Minden egyedi 3D élen a motor **egyszer** lefuttat egy 1D adaptív felosztást (rekurzív felezés: ha az él felezőpontjában a `macro_disp` érték eltérése a két végpont lineáris interpolációjától nagyobb, mint az él $\epsilon$ tűrése, akkor kettévágja, amíg el nem éri az $\epsilon$\-t vagy a `min_edge_len_m`\-et).  
   * Az eredmény egy $t\in [0.0,1.0]$ tömb az él mentén.  
   * **Miért kulcsfontosságú ez?** Ha két szomszédos (akár össze nem kötött\!) háromszög ugyanazon a 3D élen osztozik, mindkettő pontosan ugyanazokat a $t$ osztópontokat fogja kényszerpontként beilleszteni a saját 2D CDT-jébe. Így a két lap határán a csúcspontok **tökéletesen illeszkednek (nulla T-junction, nulla rés)**.

---

### 4\. Lépés: UV-térbeli Adaptív CDT (A Mag-algoritmus)

Ez a lépés fut párhuzamosan (`rayon`) minden egyes háromszögön:

1. **Gyors kiszűrés (Early Exit):**  
   * Ha a háromszög átlagos cél-hibahatára $\epsilon > \text{disp\_height\_m}$ (túl messze van a kamerától), vagy a háromszög UV-területe közel nulla (elfajult UV) $\rightarrow$ **kihagyjuk a CDT-t**, az eredeti háromszög változatlanul megy tovább.  
2. **CDT inicializálás (`spade`):**  
   * Létrehoz egy üres 2D `ConstrainedDelaunayTriangulation` példányt.  
   * Beilleszti a háromszög 3 sarokpontját (UV-ban) és a 3\. lépésben kiszámolt 1D él-osztópontokat **kényszerélekként (`add_constraint_edge`)** a háromszög 3 oldalán.  
3. **Error-Driven Greedy Refinement (Adaptív belső pontbeszúrás):**  
   * Egy prioritási sorban (`BinaryHeap`) tárolja a CDT aktuális belső háromszögeit a **becsült geometriai hibájuk** szerint csökkenő sorrendben.  
   * **Hiba kiértékelése egy CDT-háromszögre:**  
     * A háromszög belsejében (pl. súlypont \+ 3 élfelező vagy egy kis 4–7 pontos mintavételi rács) megméri a valós $\text{macro\_disp}(u, v) \cdot \text{disp\_height\_m}$ értéket.  
     * Összehasonlítja a háromszög 3 sarkából lineárisan interpolált magassággal.  
     * A maximális eltérés (`max_err_m`) és annak $(u,v)$ helye adja a háromszög hibáját.  
   * **Ciklus:**  
     * Kiveszi a legnagyobb hibájú háromszöget a sorból.  
     * Ha $\text{max\_err\_m} \le \text{local\_epsilon}$ VAGY a háromszög területe/élhossza kisebb, mint `min_edge_len_m` VAGY elértük a `max_verts_per_face` korlátot $\rightarrow$ **KÉSZ (kilépés)**.  
     * Egyébként beszúrja a maximális hiba $(u,v)$ pontját a `spade` CDT-be (`insert`). A `spade` automatikusan újra-háromszögeli a lokális környezetet (Delaunay flip).  
     * Az újonnan létrejött néhány háromszögre újraszámolja a hibát és visszateszi őket a prioritási sorba.  
   * *Eredmény:* A tégla sík felületén a hiba $0$, így $0$ pont kerül bele. A fuga mentén a hiba nagy, így a prioritási sor automatikusan sűrű, tűéles háromszög-szalagot húz a fuga köré.

---

### 5\. Lépés: 3D Visszavetítés és `disp_mask` számítás

A CDT-ből kijövő minden 2D $(u,v)$ csúcspontot vissza kell transzformálni 3D-be:

1. **Baricentrikus visszavetítés:**  
   * Mivel egy eredeti 3D háromszögön dolgozunk, a 2D UV-háromszög csúcsaihoz ($U{V}_{0},U{V}_{1},U{V}_{2}$) képest kiszámoljuk az új pont baricentrikus koordinátáit $({w}_{0},{w}_{1},{w}_{2})$.  
   * A 3D pozíció pontosan: $${P}_{3D}={w}_{0}{P}_{0}+{w}_{1}{P}_{1}+{w}_{2}{P}_{2}$$  
     &nbsp;*(Teljesen sík marad a lap síkjában\!)*  
   * A normálvektor: $$N_{3D} = \text{normalize}(w_0 N_0 + w_1 N_1 + w_2 N_2)$$  
2. **`disp_mask` számítása:**  
   * Minden új 3D ponthoz megmérjük a legrövidebb távolságát ($d_{\text{lock}}$) a lap **Lock** státuszú (nyitott vagy éles sarok) éleitől.  
   * A maszk értéke: $$\text{disp\_mask} = \text{smoothstep}(0.0, \text{mask\_falloff\_m}, d_{\text{lock}})$$  
   * *Eredmény:* A falak $9{0}^{\circ }$\-os sarkainál $0.0$ (nem nyílik szét), a fal belsejében $1.0$ (teljes kidomborodás).

---

### 6\. Lépés: Összeszerelés és Vertex Hegesztés (Welding)

Mivel a `rayon` szálak külön-külön állítják elő az egyes lapok új hálóit:

1. A végén egy gyors, párhuzamosítható **Spatial Hash / Quantized Position Merge** (pl. `HashMap<(i64, i64, i64, i32, i32), u32>` a kvantált 3D pozíció \+ UV alapján) összehegeszti a közös éleken lévő azonos csúcspontokat, hogy ne legyenek duplikált vertexek.  
2. A kész lapított tömböket (`out_positions`, `out_loop_verts`, `out_loop_uvs`, `out_disp_mask`) a `PyO3` átadja a Blender Python kódnak a `foreach_set()` betöltéshez.

---

## 4\. Kritikus Edge-Case-ek és Fail-Safe Szabályok

1. **Elfajult / Zéró területű UV-k:** CAD exportoknál gyakori, hogy egy keskeny élnek minden UV pontja egyetlen pontban van ($\text{area}_{uv} < 10^{-9}$). Ilyenkor a baricentrikus transzformáció `NaN`\-t adna. **Szabály:** Ha $\text{area}_{uv} < 10^{-9}$, a lapot érintetlenül át kell engedni (`disp_mask = 0.0`).  
2. **Átfedő / Megfordított UV-k (Inverted Winding):** Ha egy lap UV-ja tükrözött (negatív előjelű 2D terület), a `spade` CDT-ből kijövő háromszögek winding order-e megfordulhat, amitől kifordulnak a normálok Blenderben. **Szabály:** A visszavetítés után ellenőrizni kell az új 3D háromszög normálvektorának skaláris szorzatát az eredeti lap normáljával ($\text{dot} < 0.0$ esetén felcserélni a 2\. és 3\. vertex indexet).  
3. **Túl hosszú, tűszerű CAD háromszögek:** Ha egy $20\text{ m}$ hosszú, $5\text{ cm}$ széles párkány egyetlen háromszög, a 2D UV-térben is extrém keskeny lesz, ami numerikus hibát okozhat a `spade`\-ben. **Szabály:** A `spade` koordinátákat a lap UV bounding-boxa mentén lokálisan normalizálni kell ($[0,1]$\-re skálázni a CDT idejére), majd visszaskálázni.  
4. **Kényszerélek metszése (Self-intersecting UV):** Mivel a 2\. lépésben az `earcutr` már háromszögekre bontotta az n-gonokat, egy háromszög 3 éle **soha nem metszheti önmagát**, így a `spade` `add_constraint_edge` hívása 100%-ban biztonságos és nem fog pánikolni (panic).  
5. **Memória- és időkorlát (Hard Budget):** A `max_verts_per_face` és a `max_total_verts` korlátok biztosítják, hogy egy extrém kicsi hibatűrés se fagyassza le a rendszert.