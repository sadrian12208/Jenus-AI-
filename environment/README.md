# Jenus AI — Environment Setup Guide (Phase 2)

এই ফোল্ডারে Google Colab (T4 / L4 / A100) এবং লোকাল Core i3 (CPU-only) উভয় পিসির জন্য অটো-ডিটেক্টিং সেটআপ ও সেফটি টুল রয়েছে।

## ফাইলসমূহ

- `environment_check.py`: Python, OS, CPU, RAM, Disk, CUDA, PyTorch, GPU VRAM এবং ইনস্টল থাকা লাইব্রেরি ডিটেক্ট করে; হার্ডওয়্যার অনুযায়ী ট্রেনিং প্রোফাইল সাজেস্ট করে।
- `install_dependencies.py`: হার্ডওয়্যার অনুযায়ী প্যাকেজ ইনস্টল করে (যেমন T4-এ `fp16` + `QLoRA`, লোকালে `bitsandbytes` বাদ দিয়ে হালকা FastAPI/RAG)। কোনো প্যাকেজ ফেইল করলে র‍্যান্ডম প্যাকেজ রিট্রাই না করে কারণ ও সমাধান দেখায়।
- `setup_environment.ipynb`: Google Colab-এ চালানোর জন্য প্রস্তুত নোটবুক (GPU ডিটেকশন -> Repo sync -> ডিপেনডেন্সি ইনস্টল -> Google Drive চেকপয়েন্ট মাউন্ট)।
- `cleanup_jenus_artifacts.ps1` / `cleanup_jenus_artifacts.bat`: ১-ক্লিক ক্লিনআপ টুল (`E:\jenus training repo`, `.cache`, এবং C-ড্রাইভ লগড আইটেম নিরাপদে মুছে ফেলার জন্য)।

## C ড্রাইভ সেফটি নীতি (লোকাল পিসির জন্য)

লোকাল Windows পিসিতে `install_dependencies.py` চালানোর সময় অটোমেটিক:
- `PIP_CACHE_DIR = E:\jenus Ai\.cache\pip`
- `HF_HOME = E:\jenus Ai\.cache\huggingface`
- `TORCH_HOME = E:\jenus Ai\.cache\torch`
সেট করে দেয়, যাতে C ড্রাইভে ভারী মডেল বা প্যাকেজ ক্যাশ জমা না হয়।

## কমান্ড

```bash
# ১. হার্ডওয়্যার ও প্যাকেজ রিপোর্ট দেখা
python environment/environment_check.py

# ২. ড্রাই-রান (কিছু ইনস্টল না করে কী কী ইনস্টল হবে দেখা)
python environment/install_dependencies.py --dry-run

# ৩. লোকাল পিসিতে (শুধু FastAPI + RAG + UI টুল)
python environment/install_dependencies.py --mode local

# ৪. Google Colab GPU-তে
python environment/install_dependencies.py --mode colab
```
