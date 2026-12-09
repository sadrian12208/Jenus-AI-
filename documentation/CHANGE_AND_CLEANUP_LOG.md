# Jenus AI — System Changes & Cleanup Log

এই ফাইলে প্রজেক্ট চলাকালীন লোকাল পিসিতে (বিশেষ করে **C ড্রাইভ** ও **E ড্রাইভে**) কী কী ফাইল, ক্যাশ বা ফোল্ডার তৈরি/ডাউনলোড করা হয়েছে তার সম্পূর্ণ হিস্ট্রি রাখা হচ্ছে—যাতে প্রয়োজনে **১ ক্লিকেই** অপ্রয়োজনীয় সবকিছু মুছে ফেলা যায়।

---

## ১. C ড্রাইভ স্ট্যাটাস (লক্ষ্য: ≤ ১–২ GB; বর্তমান: 0 MB)

- **নীতি:** `environment/install_dependencies.py` লোকাল পিসিতে `PIP_CACHE_DIR`, `HF_HOME`, ও `TORCH_HOME` সব **`E:\jenus Ai\.cache\`**-এ রিডাইরেক্ট করে, যাতে C ড্রাইভে ভারী ডেটা জমা না হয়।
- **C ড্রাইভে Jenus-সৃষ্ট নতুন ডাউনলোড/ফোল্ডার:**
  - `0 MB` — এখন পর্যন্ত C ড্রাইভে কোনো নতুন প্যাকেজ, মডেল বা ক্যাশ ডাউনলোড করা হয়নি।

---

## ২. E ড্রাইভ স্ট্যাটাস (লক্ষ্য: ≤ ৩–৪ GB; বর্তমান অতিরিক্ত ডাউনলোড: ~508.4 MB)

| তারিখ | পাথ | উদ্দেশ্য | সাইজ (যাচাইকৃত) | কীভাবে ডিলিট করবেন |
|---|---|---|---:|---|
| 2026-12-09 | `E:\jenus Ai\legacy_v1\` | আগের প্রোটোটাইপ ফাইলগুলোর নিরাপদ ব্যাকআপ | < 1 MB | চাইলে `legacy_v1` ডিলিট করা যাবে |
| 2026-12-09 | `E:\jenus training repo\OLMo` | Phase 1 রেফারেন্স repo (`--depth 1`) | 382.41 MB | `cleanup_jenus_artifacts.bat` -> অপশন `[2]` |
| 2026-12-09 | `E:\jenus training repo\transformers` | Phase 1 রেফারেন্স repo (`--depth 1`) | 112.84 MB | `cleanup_jenus_artifacts.bat` -> অপশন `[2]` |
| 2026-12-09 | `E:\jenus training repo\gpt-neox` | Phase 1 রেফারেন্স repo (`--depth 1`) | 8.23 MB | `cleanup_jenus_artifacts.bat` -> অপশন `[2]` |
| 2026-12-09 | `E:\jenus training repo\litgpt` | Phase 1 রেফারেন্স repo (`--depth 1`) | 3.92 MB | `cleanup_jenus_artifacts.bat` -> অপশন `[2]` |
| 2026-12-09 | `E:\jenus training repo\nanoGPT` | Phase 1 রেফারেন্স repo (`--depth 1`) | 1.00 MB | `cleanup_jenus_artifacts.bat` -> অপশন `[2]` |
| 2026-12-09 | `E:\jenus Ai\.cache\` | লোকাল pip/HF/torch ক্যাশ ফোল্ডার | 0.00 MB | `cleanup_jenus_artifacts.bat` -> অপশন `[3]` |

**মোট অতিরিক্ত ডাউনলোড (E ড্রাইভ):** **508.40 MB** (~0.50 GB — ৩–৪ GB সীমার অনেক নিচে)।

---

## ৩. ১-ক্লিক ক্লিনআপ টুল

পিসি থেকে যেকোনো সময় ডাউনলোড করা রিসার্চ repo বা ক্যাশ নিরাপদে ডিলিট করতে নিচের যেকোনো একটি রান করুন:
- ডাবল-ক্লিক: `E:\jenus Ai\environment\cleanup_jenus_artifacts.bat`
- অথবা PowerShell: `powershell -ExecutionPolicy Bypass -File "E:\jenus Ai\environment\cleanup_jenus_artifacts.ps1"`
