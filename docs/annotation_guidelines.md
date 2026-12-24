# VisionForge Annotation Guidelines (CVAT 1-Page Standard)

> **Rule #1:** Two annotators inspecting the same CCTV frame must produce consistent bounding boxes and class IDs. Never guess on blurry or unrecognizable objects.

## 1. Locked Class Schema (Zero Order Changes Allowed)

| Class ID | Label | Scope Examples |
| :---: | :--- | :--- |
| `0` | `car` | Sedans, hatchbacks, SUVs, taxis, minivans |
| `1` | `motorcycle` | Two-wheelers, scooters, motorbikes |
| `2` | `bus` | City buses, highway coaches, school buses |
| `3` | `truck` | Cargo trucks, lorries, pickup/box trucks, semi-trailers |

## 2. Bounding Box & Edge-Case Rules

1. **Tight Bounding Boxes:** Box edges must hug the visible vehicle tightly (`<= 5%` background margin).
2. **Occlusion (Partially Hidden):** Label if `>= 30–40%` of the vehicle is visible AND class is unambiguous. Draw the box ONLY around the visible portion.
3. **Truncation (Cut Off by Frame Edge):** Label the visible part if vehicle class is clearly recognizable.
4. **Overlapping / Crowded Traffic:** Label each distinguishable vehicle separately; skip tiny `< 10–15 px` blurred blobs on the distant horizon.
5. **Blurry / Glare / Uncertain Class:** Never guess. Skip or tag `review` in CVAT.
6. **Verified Negative Images:** Empty road frames (`0` vehicles) are kept deliberately to reduce false positives.

## 3. Export Rule (CVAT Web -> Local)

* **Format:** `Ultralytics YOLO Detection 1.0`
* **Row Format:** `<class_id> <x_center> <y_center> <width> <height>` (normalized `0.0–1.0`)
