# Data

`Images.zip` (590 SICM height maps of live cells, 44 MB) is the challenge dataset from the organisers' challenge 1.2 starter kit (KalininGroup/2026_ML_for_Microscopy). It was published by Zahra Ayar, Marcos Penedo, Jialin Shi, Barney Drake and Georg Fantner (EPFL) as "SICM images dataset", Zenodo record 24306933, licence CC BY-SA 4.0: https://zenodo.org/records/24306933 . The file here is that file, unchanged (MD5 cc497b621a5a376f8034efb9854403f6), redistributed under CC BY-SA 4.0. Derived files in this repository that contain frames of it (`demo/data.json`, figures, notebook outputs) are shared under the same licence.

Unpack it:

```bash
python -c "from src.data import unzip_images; unzip_images('data/Images.zip')"   # -> data/Images/
```
