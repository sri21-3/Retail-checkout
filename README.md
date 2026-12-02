# Retail Checkout Object Detection

This project detects retail products in checkout images. It sends uploaded images to a Roboflow workflow and returns product labels, bounding boxes, confidence scores, and per-class counts. The detector is configured for **45 product classes**.

## Product classes

1. AASHIRVAAD ATTA 2KG
2. AASHIRVAAD ATTA 5KG
3. All Out Ultra 270ml
4. ARIEL POWER GEL FRONT LOAD LIQUID 1.8 L
5. Bingo Original Style Potato Chips-Chilli Sprinkled 75 g
6. BOURBON DUKES BISCUT 125 g
7. Britannia Vita Marie Gold 248 g
8. CADBURY OREO CHOCO CREME FAMILY PACK 3 x 91.85 g
9. CINTHOL ORIGINAL SOAP X 4
10. COLGATE MAX FRESH 150g
11. Comfort After Wash Lily Fresh Fabric Conditioner 800 ml
12. Comfort Desire Fabric Conditioner 850 ml
13. Comfort Perfume Deluxe Royale Fabric Conditioner 800 ml
14. DABUR HONEY 750g
15. DABUR RED AYURVEDIC FAMILY PACK TOOTH PASTE 200g 100g
16. DABUR RED AYURVEDIC TOOTH PASTE 150 g
17. Dabur Red Bae Fresh Gel 2 x 300g
18. DETTOL ANTISEPTIC LIQUID 1300 ml
19. EXO ROUND GINGER
20. GODREJ NO.1 LIME ALOVERA
21. HIDE AND SEEK FILLS
22. Kurkure Chilli Chatka 72 g
23. LAYS CHILE LIMON CHIPS 48g
24. LAYS CLASSIC SALTED 75 g
25. LIZOL DISINFECTANT CITRUS 1.8 L
26. LIZOL DISINFECTANT FLORAL 975ML
27. LOTTE CHOCO PIE ORIGINAL With Rich Marshmallow x 18 23g
28. MAGGI NOODLES x 1
29. MAGGI NOODLES x 4
30. MORTEIN X3 REFILLS
31. MOTHERS MIXED PICKLE 1kg
32. OMNIGEL ROLL-ON PAIN EXPERT
33. ORGANIC RED POHA
34. ORGANIC WHITE POHA
35. PARLE MONACO x 8
36. PARLE-G 800g
37. PUFFED RICE
38. SANDWICHBREAD 800 G
39. SUNLITE CLOVES 100 g
40. SURF EXCEL MATIC FRONTLOAD 1L
41. SURF EXCEL MATIC LIQUID 50 g
42. VIM DISHWASH LEMON
43. YIPPEE MAGIC MASALA x 4
44. Yoga Bar Dark Chocolate Cranberry Super Muesli 400 g
45. Yogabar Super Muesli 400g

## Backend setup

The backend is a FastAPI application. It requires Python and a Roboflow API key with access to the configured retail checkout workflow.

1. Open a terminal in `app\backend`.
2. Create and activate a virtual environment, then install the dependencies:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

3. Create an `.env` file in `app\backend` and provide your Roboflow API key:

   ```text
   ROBOFLOW_API_KEY=your_api_key
   ```

   The workflow settings can also be overridden with `ROBOFLOW_WORKSPACE_NAME`, `ROBOFLOW_WORKFLOW_ID`, and `ROBOFLOW_IMAGE_INPUT_KEY`. Defaults are defined in the backend.

4. Start the development server from `app\backend`:

   ```powershell
   uvicorn main:app --reload
   ```

## Using the API

- `GET /` serves a browser-based tester for uploading an image and viewing detections.
- `GET /health` reports the active workflow configuration.
- `POST /run-workflow` accepts an image as multipart form data. Optional query parameters are `workflow_id`, `use_cache` (default `true`), and `min_confidence` (from `0` to `1`).

The detection endpoint returns the image dimensions, total detections, counts grouped by product class, individual detections, and the raw workflow result.
