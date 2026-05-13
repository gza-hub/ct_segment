# CT-felvételek automatikus szegmentálása mélytanulási módszerekkel

Ez a projekt egy szakdolgozati munka részeként készült.  
A cél egy olyan Python-alapú, parancssorból használható képfeldolgozó rendszer létrehozása volt, amely mellkasi CT-felvételeken képes tüdőelváltozások automatikus szegmentálására.

A rendszer 2D CT-szeleteken dolgozik, U-Net alapú neurális hálózatot használ, majd a modell kimenetét thresholdolással, tüdőmaszkos szűréssel és komponensszűréssel alakítja végleges bináris maszkká.

---

### Demó adathalmaz a repositoryban

A repository nem tartalmazza a teljes LIDC-IDRI alapú tanító- és validációs adathalmazt, mert annak mérete túl nagy.  
A `dataset/lidc_2d` mappában csak egy kis, 5 szeletes demó adathalmaz található, amely az inferencia kipróbálására szolgál.

A demó adathalmaz tartalma:

- `LIDC-IDRI-0264_z120.npy` – sikeres szegmentáció
- `LIDC-IDRI-0819_z303.npy` – sikeres szegmentáció
- `LIDC-IDRI-0313_z169.npy` – részleges találat
- `LIDC-IDRI-0002_z187.npy` – fals negatív példa
- `LIDC-IDRI-0479_z150.npy` – fals pozitív példa

A szakdolgozatban szereplő teljes validációs eredmények a teljes, 10609 validációs szeletet tartalmazó adathalmazon készültek. Ez a teljes adathalmaz nem része a repositorynak.

## Fő funkciók

- LIDC-IDRI alapú 2D CT-szeletek kezelése
- CT-képek előfeldolgozása
- 2D U-Net modell tanítása
- GPU-s tanítás NVIDIA CUDA támogatással
- Modell kiértékelése validációs halmazon
- Egyedi CT-szelet inferenciája fájlnév vagy index alapján
- Predikciós maszk, valószínűségi térkép és overlay kép mentése
- Szeletenkénti CSV és összegző JSON eredményfájlok készítése

---

## Projektstruktúra

```text
szakdoga-ct-segmentation/
│
├── code/
│   ├── ct_preprocessing.py
│   ├── dataset.py
│   ├── evaluate.py
│   ├── infer.py
│   ├── model.py
│   └── train.py
│
├── dataset/
│   └── lidc_2d/
│       ├── metadata.csv
│       ├── images/
│       │   ├── train/
│       │   └── val/
│       └── labels/
│           ├── train/
│           └── val/
│
├── runs/
│   ├── lidc_unet_baseline/
│   │   ├── best_model.pt
│   │   └── history.csv
│   │
│   ├── lidc_eval/
│   │   ├── eval_val_per_slice.csv
│   │   └── eval_val_summary.json
│   │
│   └── lidc_inference/
│       └── *_overlay.png
│
├── docs/
│   └── images/
│
├── requirements.txt
└── README.md
```

---

## Fontosabb fájlok

| Fájl | Szerep |
|---|---|
| `ct_preprocessing.py` | CT-előfeldolgozás, HU-konverzió, tüdőmaszk, komponensszűrés |
| `dataset.py` | Adathalmaz betöltése `metadata.csv` alapján |
| `model.py` | 2D U-Net modell definíciója |
| `train.py` | Modell tanítása és checkpoint mentése |
| `evaluate.py` | Teljes validációs halmaz kiértékelése |
| `infer.py` | Egy CT-szelet predikciója és overlay kép készítése |

---

## Telepítés

### 1. Virtuális környezet létrehozása

Windows PowerShell alatt:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

Linux/macOS alatt:

```bash
python -m venv .venv
source .venv/bin/activate
```

---

### 2. Függőségek telepítése

Általános telepítés:

```bash
pip install -r requirements.txt
```

A `requirements.txt` javasolt tartalma:

```text
torch
torchvision
numpy
scipy
scikit-image
opencv-python
pydicom
matplotlib
pandas
Pillow
```

---

## GPU / CUDA használata

A projekt NVIDIA GPU-val is futtatható.  
A használt fejlesztői gépen az alábbi videokártya állt rendelkezésre:

```text
NVIDIA GeForce GTX 1060 6GB
```

A PyTorch NVIDIA GPU esetén a `cuda` eszköznevet használja.  
A CUDA a **Compute Unified Device Architecture** rövidítése, amely az NVIDIA GPU-s számítási platformja.

CUDA-s PyTorch telepítéséhez például:

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

A GPU elérhetősége ellenőrizhető:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'nincs CUDA')"
```

Ha a CUDA elérhető, a program automatikusan GPU-n futtatja a tanítást és az inferenciát.  
Ha nem érhető el GPU, akkor CPU-n fut.

---

## Adathalmaz

A projekt a LIDC-IDRI tüdő CT-adathalmazból előkészített 2D szeleteket használ.

A feldolgozott adathalmaz elvárt szerkezete:

```text
dataset/lidc_2d/
  metadata.csv
  images/
    train/*.npy
    val/*.npy
  labels/
    train/*.npy
    val/*.npy
```

A `metadata.csv` tartalmazza többek között:

- betegazonosító,
- train/val felosztás,
- z-index,
- pozitív/negatív jelölés,
- maszk pixeleinek száma,
- kép- és maszkfájlok útvonala.

A teljes LIDC-IDRI adathalmaz mérete és felhasználási feltételei miatt a nyers CT-adatok nem feltétlenül részei a GitLab repositorynak. A reprodukáláshoz a `dataset/lidc_2d` mappát külön kell előállítani vagy bemásolni.

---

## Modell tanítása

Új tanítás indítása:

```powershell
python code/train.py --dataset-root dataset/lidc_2d --epochs 10 --batch-size 4
```

Tanítás folytatása meglévő checkpointból:

```powershell
python code/train.py --dataset-root dataset/lidc_2d --epochs 15 --batch-size 4 --resume runs/lidc_unet_baseline/best_model.pt
```

A tanítás során a program minden epoch után kiírja:

- tanítási loss,
- tanítási pozitív Dice,
- validációs loss,
- validációs pozitív Dice,
- negatív szeleteken mért fals pozitív arány,
- kiválasztási score.

A tanítás eredményei:

```text
runs/lidc_unet_baseline/best_model.pt
runs/lidc_unet_baseline/last_model.pt
runs/lidc_unet_baseline/history.csv
```

---

## Modell kiértékelése

A végső modell validációs kiértékelése:

```powershell
python code/evaluate.py --dataset-root dataset/lidc_2d --split val
```

Alapértelmezett végső beállítások:

```text
threshold = 0.7
postprocess_lung_mask = True
min_object_area = 25
```

A kiértékelés kimenete:

```text
runs/lidc_eval/eval_val_per_slice.csv
runs/lidc_eval/eval_val_summary.json
```

A szeletenkénti CSV tartalmazza többek között:

- index,
- betegazonosító,
- z-index,
- ground truth pixelek száma,
- prediktált pixelek száma,
- Dice,
- IoU,
- precision,
- recall.

---

## Egy szelet inferenciája

Egy konkrét validációs szelet inferenciája fájlnév alapján:

```powershell
python code/infer.py --dataset-root dataset/lidc_2d --split val --dataset-file LIDC-IDRI-0264_z120.npy
```

Példa explicit paraméterekkel:

```powershell
python code/infer.py --dataset-root dataset/lidc_2d --split val --dataset-file LIDC-IDRI-0264_z120.npy --threshold 0.7 --postprocess-lung-mask --min-object-area 25
```

A program kimenete:

```text
runs/lidc_inference/*_prob.npy
runs/lidc_inference/*_pred.npy
runs/lidc_inference/*_overlay.png
runs/lidc_inference/*_inference.json
```

---

## Szakdolgozati ábrák újragenerálása

A dolgozatban szereplő fő példák újragenerálása:

```powershell
python code/infer.py --dataset-root dataset/lidc_2d --split val --dataset-file LIDC-IDRI-0264_z120.npy
python code/infer.py --dataset-root dataset/lidc_2d --split val --dataset-file LIDC-IDRI-0819_z303.npy
python code/infer.py --dataset-root dataset/lidc_2d --split val --dataset-file LIDC-IDRI-0313_z169.npy
python code/infer.py --dataset-root dataset/lidc_2d --split val --dataset-file LIDC-IDRI-0002_z187.npy
python code/infer.py --dataset-root dataset/lidc_2d --split val --dataset-file LIDC-IDRI-0479_z150.npy
```

Ezek a példák a következő eseteket mutatják be:

| Szelet | Jelentés |
|---|---|
| `LIDC-IDRI-0264_z120.npy` | sikeres szegmentáció |
| `LIDC-IDRI-0819_z303.npy` | sikeres szegmentáció |
| `LIDC-IDRI-0313_z169.npy` | részleges találat |
| `LIDC-IDRI-0002_z187.npy` | fals negatív példa |
| `LIDC-IDRI-0479_z150.npy` | fals pozitív példa |

---

## Végső modell eredményei

A végsőként kiválasztott modell:

```text
runs/lidc_unet_baseline/best_model.pt
```

Végső validációs beállítás:

```text
threshold = 0.7
postprocess_lung_mask = True
min_object_area = 25
```

Validációs eredmény:

```text
Pozitív Dice: 0.3254
Negatív fals pozitív arány: 0.2268
Átlagos negatív prediktált pixelszám: 22.7343
```

Egy jól sikerült példa:

```text
Szelet: LIDC-IDRI-0264_z120.npy
Dice vs GT: 0.9685
```

---

## 10 és 15 epoch összehasonlítása

A modellt 15 epochig is továbbtanítottam.  
A 15. epoch utáni modell kevesebb fals pozitív predikciót adott, de a pozitív szeleteken mért Dice-érték csökkent.

Ezért a végső modellként a korábban kiválasztott checkpoint maradt meg.

| Modell / beállítás | Pozitív Dice | Negatív FP arány | Döntés |
|---|---:|---:|---|
| választott modell, threshold 0.7, area 25 | 0.3254 | 0.2268 | fő modell |
| 15. epoch, threshold 0.5, area 25 | 0.3048 | 0.1480 | alternatív, kevesebb FP |
| 15. epoch, threshold 0.7, area 25 | 0.2716 | 0.1120 | nem választott |

---

## Példa futtatási workflow

A projekt tipikus használati sorrendje:

```powershell
# 1. Virtuális környezet aktiválása
.\.venv\Scripts\activate

# 2. Modell kiértékelése
python code/evaluate.py --dataset-root dataset/lidc_2d --split val

# 3. Egy sikeres példa inferenciája
python code/infer.py --dataset-root dataset/lidc_2d --split val --dataset-file LIDC-IDRI-0264_z120.npy

# 4. További példák újragenerálása
python code/infer.py --dataset-root dataset/lidc_2d --split val --dataset-file LIDC-IDRI-0819_z303.npy
```

---

## Megjegyzések

A rendszer kutatási és demonstrációs célra készült.  
Nem tekinthető klinikai diagnosztikai eszköznek.

A modell egyes szeleteken magas pontosságot ér el, de a teljes validációs halmazon a teljesítménye nem egyenletes. A dolgozatban ezért külön szerepelnek:

- sikeres szegmentációk,
- részleges találatok,
- fals negatív esetek,
- fals pozitív esetek.

---

## Szerző

Gombos Géza  
Programtervező informatikus szakos hallgató  
Szegedi Tudományegyetem, Informatikai Intézet

Témavezető: Dr. Bodnár Péter  
Képfeldolgozás és Számítógépes Grafika Tanszék

---

## Licenc / felhasználás

A projekt szakdolgozati célból készült.  
A felhasznált orvosi adatokra a LIDC-IDRI adathalmaz saját felhasználási feltételei vonatkoznak.