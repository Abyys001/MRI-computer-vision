# تقسیم‌بندی MRI قلبی (پروژه ACDC)

این پروژه تصاویر MRI قلب را می‌خواند، نواحی قلب را با هوش مصنوعی جدا می‌کند و آمار پزشکی (حجم بطن، کسر تخلیه و ...) را نشان می‌دهد.

---

## این پروژه چه کار می‌کند؟

1. **داده** — فایل‌های `.nii.gz` دیتاست ACDC را از پوشه `database/` می‌خواند
2. **آموزش** — یک مدل U-Net یاد می‌گیرد قلب را روی تصویر پیدا کند
3. **تحلیل** — حجم بطن چپ/راست و کسر تخلیه (EF) را حساب می‌کند
4. **نمایش** — یک صفحه وب ساده دارید که فایل MRI آپلود کنید و نتیجه را ببینید

---

## دیتاست پروژه

دیتاست ACDC در پوشه **`database/`** قرار دارد:

```
database/
├── training/          ← آموزش و ارزیابی (بیمار ۰۰۱ تا ۱۰۰)
│   └── patient001/
│       ├── Info.cfg
│       ├── patient001_frame01.nii.gz
│       ├── patient001_frame01_gt.nii.gz
│       ├── patient001_frame12.nii.gz
│       └── patient001_frame12_gt.nii.gz
└── testing/           ← تست بدون برچسب (بیمار ۱۰۱ تا ۱۵۰)
    └── patient101/
        └── ...
```

**نکته مهم:** هر پوشه بیمار در `training/` باید فایل‌های `.nii.gz` تصویر و ماسک (`_gt`) داشته باشد. بدون این فایل‌ها آموزش شروع نمی‌شود.

- **آموزش مدل** از `database/training/` انجام می‌شود
- **ارزیابی با Dice** روی بخش جدا‌شده از همان training (چون testing برچسب ندارد)
- **آپلود تکی فایل** در داشبورد برای هر فایل `.nii.gz` کار می‌کند

---

## قبل از شروع چه چیزهایی لازم است؟

| مورد | توضیح |
|------|--------|
| Python 3.11 یا بالاتر | از python.org نصب کنید |
| دیتاست ACDC | در پوشه `database/` همین پروژه |
| (اختیاری) Docker | فقط برای روش دوم نصب |
| (اختیاری) GPU | آموزش سریع‌تر؛ بدون GPU هم روی CPU کار می‌کند |

---

## شروع کار — باز کردن ترمینال در پوشه پروژه

همه دستورهای زیر را باید **داخل پوشه اصلی پروژه** اجرا کنید (همان جایی که `README.md` و `configs/` هستند).

**ویندوز:**
- در File Explorer به پوشه پروژه بروید
- در نوار آدرس `cmd` یا `powershell` تایپ کنید و Enter بزنید
- یا راست‌کلیک روی پوشه → «Open in Terminal»

**لینوکس / مک:**
- ترمینال را باز کنید
- با `cd` به مسیری بروید که پروژه را دانلود یا کپی کرده‌اید (مسیر روی هر سیستم فرق می‌کند)

---

## روش اول — نصب بدون Docker (پیشنهادی)

### گام ۱ — ساخت محیط مجازی پایتون

**ویندوز (PowerShell یا CMD):**
```
python -m venv venv
venv\Scripts\activate
```

**لینوکس / مک:**
```
python3 -m venv venv
source venv/bin/activate
```

بعد از فعال شدن، اول خط ترمینال `(venv)` می‌بینید.

### گام ۲ — نصب کتابخانه‌ها

```
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

اگر نصب `torch` کند بود یا خطا داد (نسخه CPU):

```
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

**نکته:** پوشه `venv/` را کپی نکنید — روی هر سیستم یا مسیر جدید، دوباره `python -m venv venv` بزنید. اسکریپت نصب خودکار این کار را انجام می‌دهد.

### گام ۳ — آموزش مدل

```
python -m src.train --config configs/config.yaml
```

چه اتفاقی می‌افتد:
- داده از `database/training/` خوانده می‌شود
- مدل U-Net آموزش می‌بیند (پیش‌فرض: ۳۰ epoch)
- بهترین مدل در `checkpoints/best_model.pt` ذخیره می‌شود
- لاگ آموزش در `outputs/training_log.csv` نوشته می‌شود

**دستگاه آموزش:** در `configs/config.yaml` مقدار `device: auto` به‌صورت خودکار بهترین گزینه را انتخاب می‌کند (NVIDIA CUDA → AMD DirectML → CPU). کارت **AMD RX 580** نیاز به Python 3.11/3.12 و `pip install torch-directml` دارد.

### گام ۴ — اجرای برنامه وب (داشبورد)

ترمینال را در پوشه پروژه باز کنید و محیط مجازی را فعال کنید (`venv\Scripts\activate`).

**ویندوز (PowerShell):**
```
.\scripts\run_server.ps1
```

**لینوکس / مک:**
```
bash scripts/run_server.sh
```

**همه سیستم‌ها (با venv فعال):**
```
python scripts/run_server.py
```

مرورگر را باز کنید: **http://localhost:8000**

| آدرس | کاربرد |
|------|--------|
| http://localhost:8000 | داشبورد آپلود MRI |
| http://localhost:8000/presentation | ارائه فنی پروژه |
| http://localhost:8000/api/health | وضعیت سرور و مدل |

**مهم:** `http://0.0.0.0:8000` در مرورگر کار نمی‌کند — فقط `localhost` بزنید.

**نکته:** از `uvicorn api.main:app --reload --host 0.0.0.0` استفاده نکنید؛ روی ویندوز ممکن است خطای reload بدهد. اسکریپت‌های `run_server` این مشکل را حل می‌کنند.

فایل `.nii.gz` را آپلود کنید و نتیجه segmentation و آمار پزشکی را ببینید.

**فایل نمونه برای تست:** `sample_mri.nii.gz` در پوشه اصلی پروژه (قابل کپی و انتقال به سیستم‌های دیگر).

### نصب خودکار (پیشنهادی)

به‌جای گام ۱ و ۲، اسکریپت نصب را اجرا کنید. اگر `venv` قدیمی یا خراب باشد (مثلاً بعد از جابه‌جایی پوشه)، خودکار دوباره می‌سازد:

**ویندوز (PowerShell):**
```
.\scripts\install_local.ps1
```

**لینوکس / مک:**
```
bash scripts/install_local.sh
```

---

## روش دوم — نصب با Docker

ترمینال را در **پوشه اصلی پروژه** باز کنید، سپس:

```
docker compose up --build
```

بعد از بالا آمدن سرویس در مرورگر باز کنید: **http://localhost:8000**

(داخل Docker از `0.0.0.0` استفاده می‌شود؛ در مرورگر شما همچنان `localhost` است.)

توقف سرویس:

```
docker compose down
```

---

## دستورهای دیگر (بعد از آموزش)

**ارزیابی مدل روی داده تست:**

```
python -m src.evaluate --config configs/config.yaml --checkpoint checkpoints/best_model.pt
```

گزارش در `outputs/evaluation_report.json` ذخیره می‌شود.

**اجرای تکی روی یک بیمار (خط فرمان):**

```
python -m src.inference --config configs/config.yaml --input database/training/patient001
```

---

## ساختار پوشه‌ها

```
database/training/     دیتاست ACDC (آموزش)
database/testing/      دیتاست ACDC (تست)
configs/config.yaml    تنظیمات (مسیر داده، batch size، learning rate و ...)
src/                   کدهای اصلی یادگیری ماشین
api/                   سرور وب و داشبورد
scripts/run_server.py  اجرای داشبورد (پیشنهادی)
sample_mri.nii.gz      فایل نمونه MRI برای تست داشبورد
checkpoints/           وزن مدل آموزش‌دیده
outputs/               گزارش‌ها و تصاویر خروجی
```

---

## برچسب‌های کلاس (ACDC)

| شماره | بخش قلب |
|-------|---------|
| 0 | پس‌زمینه |
| 1 | بطن راست (RV) |
| 2 | دیواره قلب (Myocardium) |
| 3 | بطن چپ (LV) |

---

## مشکلات رایج

| مشکل | راه‌حل |
|------|--------|
| `No training samples found` | فایل‌های `.nii.gz` را در `database/training/patientXXX/` بررسی کنید |
| `Empty file` / `ImageFileError` برای `.nii` | بعضی exportها فایل را به‌صورت پوشه می‌سازند (`frame01_gt.nii/...`) — کد جدید خودکار حل می‌کند؛ برای بررسی: `python scripts/check_dataset.py` |
| `Model checkpoint not found` | اول آموزش را اجرا کنید: `python -m src.train` |
| `ModuleNotFoundError` | محیط مجازی را فعال کنید و `python -m pip install -r requirements.txt` بزنید |
| `Fatal error in launcher` / `Unable to create process` | `venv` از مسیر دیگری کپی شده — پوشه `venv` را حذف کنید و `.\scripts\install_local.ps1` یا `python -m venv venv` دوباره بزنید |
| آموزش خیلی کند است | `device: auto` بگذارید؛ `batch_size: 16` و `epochs: 30` در config.yaml |
| GPU AMD کار نمی‌کند | Python 3.14 با DirectML سازگار نیست — venv با Python 3.11/3.12 بسازید و `pip install torch-directml` بزنید |
| صفحه وب باز نمی‌شود | سرور را با `.\scripts\run_server.ps1` اجرا کنید و **http://localhost:8000** باز کنید (نه `0.0.0.0`) |
| خطای reload سرور | به‌جای uvicorn مستقیم از `python scripts/run_server.py` استفاده کنید |

---

## ارائه فارسی پروژه

ابتدا سرور را اجرا کنید (`.\scripts\run_server.ps1`)، سپس:

- **وب:** http://localhost:8000/presentation
- **PDF:** `ارائه-کد.pdf` (ارائه سورس کد و ارتباط با مقاله)
- **فایل HTML:** `api/static/presentation.html`

---

## فایل‌های PDF راهنما

| فایل | محتوا |
|------|--------|
| **`اموزش نصب.pdf`** | راهنمای نصب و اجرای پروژه |
| **`ارائه-کد.pdf`** | ارائه سورس کد — ارتباط کد با مقاله، ماژول‌ها، U-Net، آموزش و شاخص‌های بالینی |

برای ساخت دوباره PDFها:

```
python scripts/generate_install_pdf.py
python scripts/generate_code_presentation_pdf.py
```



dataset link: https://www.kaggle.com/datasets/mohamedhedidjemaa/dataset-from-the-miccai-challenge-2017