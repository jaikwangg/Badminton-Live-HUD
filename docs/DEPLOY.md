# Deploy หน้างาน (Docker)

เครื่อง Linux ที่มีการ์ด NVIDIA + NVIDIA Container Toolkit รัน HUD กับ SRT relay (mediamtx) ใน `docker/compose.yaml` ส่วน OBS อยู่เครื่องไหนก็ได้ใน LAN

```
กล้อง ──SRT──▶ mediamtx :8890 ──┬──▶ HUD (source: srt)
                                └──▶ OBS Media Source
HUD :8080/overlay/ ──▶ OBS Browser Source      HUD :8080/ ──▶ หน้า operator
```

## ติดตั้งครั้งแรก
1. ติดตั้ง Docker, NVIDIA driver (แนะนำ 560 ขึ้นไป ใช้ 550 ได้) และ NVIDIA Container Toolkit
2. clone repo แล้วใส่ไฟล์โมเดลใน `models/`: `shuttle.onnx` และ `yolo11s-pose.pt`
3. `cp docker/venue.example.yaml docker/venue.yaml` (ต้องมีไฟล์นี้ก่อน `up` ไม่งั้น Docker จะสร้างเป็นโฟลเดอร์แทน แล้ว capture จะล่มวน) แล้วแก้ขนาดภาพ, fps และ URL ของ SRT ให้ตรงกับกล้อง
4. `docker compose -f docker/compose.yaml up -d --build`
   - เปิดครั้งแรกต้องต่อ internet (Ultralytics อาจโหลดแพ็กเกจเพิ่มตอน export) หรือก๊อป `models/*.engine` ที่ build บนเครื่องรุ่นเดียวกันมาวางไว้ก่อน
   - เปิดครั้งแรกจะ build TensorRT engine ของเครื่องนั้นลง `models/*.engine` ใช้เวลา ~3 นาที ครั้งต่อไปไม่ build ซ้ำ
   - engine ผูกกับรุ่นการ์ดจอและเวอร์ชัน TensorRT ถ้าเปลี่ยนการ์ดหรืออัปเดต image ให้ลบ `models/*.engine` ทิ้ง ระบบจะ build ใหม่ให้เอง

## กล้องและ OBS
- กล้องหรือมือถือส่ง SRT ไปที่ `srt://<เครื่อง HUD>:8890?streamid=publish:cam`
- OBS เพิ่ม Media Source: `srt://<เครื่อง HUD>:8890?streamid=read:cam`
- OBS เพิ่ม Browser Source: `http://<เครื่อง HUD>:8080/overlay/` แล้วตั้ง video delay ของภาพกล้องให้เท่ากับ `latency_ms_p50` จาก `/health`

## ก่อนแมตช์
1. เปิด `http://<เครื่อง HUD>:8080/` (หน้า operator) แล้วคาลิเบรตคอร์ทและตั้งชื่อผู้เล่น
2. `curl http://<เครื่อง HUD>:8080/health` ต้องได้ `fps` ราว 60 และ `players`, `shuttle` เป็น `ok` (`audio` เป็น `down` ถ้าไม่ได้เปิด)

## ข้อมูลและ log
ทุกอย่างอยู่ใน `data/`
- `hud.yaml`: config ที่รวมแล้ว
- `court_calib.json`: ผลคาลิเบรต
- `logs/`: log ของแต่ละ worker
- `recordings/`: วิดีโอ mkv + `events.jsonl` ต่อ session

## คำสั่งที่ใช้บ่อย
| ทำอะไร | คำสั่ง |
|---|---|
| ดู log | `docker compose -f docker/compose.yaml logs -f hud` |
| restart | `docker compose -f docker/compose.yaml restart hud` |
| หยุด | `docker compose -f docker/compose.yaml down` |
| benchmark ด้วยคลิป (หยุด `hud` ก่อน เพราะใช้ port เดียวกัน) | `docker compose -f docker/compose.yaml run --rm --no-deps -v /path/clips:/clips:ro hud python /app/tools/benchmark.py --replay /clips/x.mp4 --config /config/venue.yaml` |

## ถ้าระบบล่ม
- worker ตัวไหนล่ม supervisor ใน container จะเปิดใหม่ให้เอง
- ถ้า supervisor เองล่ม Docker จะเปิด container ใหม่ (`restart: unless-stopped`) ทดสอบแล้วใช้เวลา ~3 วิ
- container ได้ `/dev/shm` ใหม่ทุกครั้งที่เปิด จึงไม่เจอปัญหา frame ring ค้าง
- `docker kill` หรือ `docker stop` นับเป็นการสั่งหยุดเอง Docker จะไม่เปิดให้ใหม่ ต้อง `up -d` เอง
