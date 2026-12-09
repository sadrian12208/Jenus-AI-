# Legacy v1 Archive (`E:\jenus Ai\legacy_v1`)

এই ফোল্ডারে আগের `Jenus AI v1/v2` প্রোটোটাইপের ফাইলগুলো নিরাপদ ব্যাকআপ হিসেবে রাখা হয়েছে যাতে নতুন **Jenus AI (Scryvian AI)** আর্কিটেকচার পরিষ্কারভাবে শূন্য থেকে সাজানো যায় এবং কোনো আগের কাজ হারিয়ে না যায়।

## সংরক্ষিত ফাইল ও কোনগুলো পুনর্ব্যবহারযোগ্য (Common / Reusable)

| ফাইল / ফোল্ডার | অবস্থা | নতুন প্রজেক্টে ব্যবহার |
|---|---|---|
| `data/ChatLog.json` | সংরক্ষিত | পুরোনো চ্যাট লগ — রেফারেন্স ও হিস্ট্রি মাইগ্রেশনের জন্য রাখা হয়েছে |
| `backend/brain/memory.py` | Common / Reusable | SQLite মেমরি ও কনভার্সেশন হিস্ট্রি ডিজাইন নতুন চ্যাটবট ব্যাকএন্ডে রেফারেন্স/ইমপ্রুভ করা হবে |
| `backend/brain/code_engine.py` | Common / Reusable | ভবিষ্যতের এজেন্ট টুল-কলিং ফেজে কোড হেল্পারের ভিত্তি হিসেবে কাজে লাগবে |
| `backend/brain/decision_engine.py` | Common / Reference | সিস্টেম/PC কমান্ড রাউটিংয়ের প্যাটার্ন ভবিষ্যতের এজেন্ট ওয়ার্কফ্লোতে কাজে লাগবে |
| `model/`, `configs/`, `tokenizer/`, `training/` | Educational / v1 Prototype | ছোট `jenus-tiny-5m` from-scratch PyTorch প্রোটোটাইপ — শিক্ষামূলক রেফারেন্স হিসেবে রাখা হয়েছে |
| `backend/model.py` | Deprecated (v1) | পুরোনো `cohere` API-নির্ভর কোড — নতুন সিস্টেমে ব্যবহার হবে না |
| `training/train_image_model.py`, `train_intent.py` | Deprecated (v1) | অসম্পূর্ণ/ডামি প্রোটোটাইপ — নতুন সিস্টেমে ব্যবহার হবে না |
| `requirements.txt`, `.env` | Archived | পুরোনো কনফিগারেশন — নতুন রুট `requirements.txt` ও `.env.example` তৈরি করা হচ্ছে |
