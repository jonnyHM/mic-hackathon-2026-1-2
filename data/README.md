# Data

Put the challenge dataset `Images.zip` (590 SICM height maps of live cells, handed out to participants by the challenge organisers) in this folder as `data/Images.zip`. It is not in this repository because no licence is stated for it.

Then unpack it:

```bash
python -c "from src.data import unzip_images; unzip_images('data/Images.zip')"   # -> data/Images/
```
