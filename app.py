import streamlit as st
import cv2
import pytesseract
import pandas as pd
import numpy as np
import re
import io
import zipfile
import os
import base64

# --- Session State Management ---
if "batches" not in st.session_state:
    st.session_state.batches = []
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0
if "batch_counter" not in st.session_state:
    st.session_state.batch_counter = 1
if "is_processed" not in st.session_state:
    st.session_state.is_processed = False
if "excel_data" not in st.session_state:
    st.session_state.excel_data = None

def reset_processing_state():
    """Clears the generated Excel file if the queue is modified."""
    st.session_state.is_processed = False
    st.session_state.excel_data = None

def get_base64_of_bin_file(filename):
    """Loads a file into base64 for CSS injection."""
    if os.path.exists(filename):
        with open(filename, 'rb') as f:
            return base64.b64encode(f.read()).decode()
    return None

def is_overview_filename(filename):
    """Checks if a filename follows the '<Color> Overview.<ext>' pattern."""
    name_without_ext = filename.rsplit('.', 1)[0]
    parts = name_without_ext.split(' ', 1)
    return len(parts) >= 2 and parts[1].strip().lower() == 'overview'

def is_valid_spectra_image(image_bytes):
    """Screens a material screenshot during upload for WL and % headers."""
    file_bytes = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        return False

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    left_panel = gray[:, :int(width * 0.10)]
    
    left_panel = cv2.resize(left_panel, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    _, left_panel = cv2.threshold(left_panel, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    text = pytesseract.image_to_string(left_panel, config=r'--oem 3 --psm 6')
    return 'WL' in text.upper() and '%' in text

def find_overview_table_crop(img):
    """
    Uses 'Trial Name' as the top-left origin, finds the thin horizontal black
    bounding-box line below the table, and bounds the right side past 'MI-(1,4)'.
    Returns the grayscale crop of the table region, or None if not found.
    """
    h, w = img.shape[:2]
    search_x0 = int(w * 0.15)
    search_y0 = int(h * 0.25)
    search_x1 = int(w * 0.85)
    search_y1 = int(h * 0.82)

    roi = img[search_y0:search_y1, search_x0:search_x1]
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # Strip pastel row highlights (e.g. green selection row) while keeping text dark
    _, roi_clean = cv2.threshold(roi_gray, 200, 255, cv2.THRESH_BINARY)

    scale = 2
    roi_up = cv2.resize(roi_clean, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    data = pytesseract.image_to_data(roi_up, config=r'--oem 3 --psm 6', output_type=pytesseract.Output.DICT)

    origin_x = None
    origin_y = None
    right_x = None

    n_boxes = len(data['text'])
    for i in range(n_boxes):
        word = data['text'][i].strip()
        if not word:
            continue
        wx = data['left'][i] // scale + search_x0
        wy = data['top'][i] // scale + search_y0
        ww = data['width'][i] // scale

        if word.upper() == 'TRIAL':
            origin_x = max(search_x0, wx - 10)
            origin_y = max(search_y0, wy - 8)

        if 'MI-(1,4)' in word.upper() or re.search(r'MI-\(1,\d+\)', word.upper()):
            candidate_right = min(w - 10, wx + ww + 30)
            if right_x is None or candidate_right > right_x:
                right_x = candidate_right

    if origin_x is None or origin_y is None:
        return None

    if right_x is None or right_x <= origin_x + 250:
        right_x = min(w - 10, origin_x + int(w * 0.42))

    full_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bottom_y = None
    scan_width = right_x - origin_x
    for y in range(origin_y + 35, min(h - 10, int(h * 0.85))):
        dark_pixels = np.sum(full_gray[y, origin_x:right_x] < 185)
        if dark_pixels > scan_width * 0.75:
            bottom_y = y
            break

    if bottom_y is None:
        bottom_y = min(h - 10, int(h * 0.74))

    crop = full_gray[origin_y:bottom_y, origin_x:right_x]
    if crop.size == 0:
        return None

    return crop

def is_valid_overview_image(image_bytes):
    """Screens an Overview screenshot during upload by locating the Trial Name table."""
    file_bytes = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        return False
    return find_overview_table_crop(img) is not None

def screen_uploaded_image(filename, img_bytes):
    """Routes image validation based on whether it is an Overview or Material screenshot."""
    if is_overview_filename(filename):
        return is_valid_overview_image(img_bytes)
    return is_valid_spectra_image(img_bytes)

def handle_upload():
    """Callback to process, screen, and queue files immediately when uploaded."""
    upload_key = f"uploader_{st.session_state.uploader_key}"
    uploaded_files = st.session_state.get(upload_key)
    
    if not uploaded_files:
        return
        
    current_batch = []
    skipped_count = 0
    
    for f in uploaded_files:
        if f.name.lower().endswith('.zip'):
            try:
                with zipfile.ZipFile(f, 'r') as zip_ref:
                    for zip_info in zip_ref.infolist():
                        if zip_info.is_dir() or zip_info.filename.startswith('__MACOSX') or os.path.basename(zip_info.filename).startswith('.'):
                            continue
                        if zip_info.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                            base_name = os.path.basename(zip_info.filename)
                            img_bytes = zip_ref.read(zip_info.filename)
                            if screen_uploaded_image(base_name, img_bytes):
                                current_batch.append({
                                    'name': base_name,
                                    'bytes': img_bytes
                                })
                            else:
                                skipped_count += 1
            except Exception as e:
                st.error(f"Failed to read ZIP file {f.name}: {e}")
        else:
            img_bytes = f.getvalue()
            if screen_uploaded_image(f.name, img_bytes):
                current_batch.append({
                    'name': f.name,
                    'bytes': img_bytes
                })
            else:
                skipped_count += 1
    
    if current_batch:
        st.session_state.batches.append({
            'batch_id': st.session_state.batch_counter,
            'files': current_batch
        })
        st.session_state.batch_counter += 1
        reset_processing_state()
        
    st.session_state.uploader_key += 1
    
    if skipped_count > 0:
        st.toast(f"Screened out {skipped_count} irrelevant files missing data tables.", icon="🗑️")

def undo_last_upload():
    if st.session_state.batches:
        st.session_state.batches.pop()
        if not st.session_state.batches:
            st.session_state.batch_counter = 1
        reset_processing_state()

def clear_all_uploads():
    st.session_state.batches.clear()
    st.session_state.batch_counter = 1
    reset_processing_state()

def extract_data_from_image(image_bytes, start_wl, end_wl, interval):
    """Decodes material screenshot and extracts the WL vs %R/%T table."""
    file_bytes = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        return pd.DataFrame(), False

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    left_panel = gray[:, :int(width * 0.10)] 
    
    left_panel = cv2.resize(left_panel, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    _, left_panel = cv2.threshold(left_panel, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    text = pytesseract.image_to_string(left_panel, config=r'--oem 3 --psm 6')
    if 'WL' not in text.upper() or '%' not in text:
        return pd.DataFrame(), False
    
    expected_wls = list(range(start_wl, end_wl + 1, interval))
    data_dict = {wl: None for wl in expected_wls}
    
    for line in text.split('\n'):
        match = re.search(r'(\d{3,4})\s*[^\d]*(\d+[\.,]\d+|\d+)', line.strip())
        if match:
            wl = int(match.group(1))
            raw_val = match.group(2).replace(',', '.')
            val = float(raw_val)
            if val > 100:
                val = val / 100
            if wl in data_dict:
                data_dict[wl] = val
                
    df = pd.DataFrame([{'WL (nm)': k, 'Value': v} for k, v in data_dict.items() if v is not None])
    return df, True

def _parse_float(s):
    try:
        return float(s.replace(',', '.'))
    except ValueError:
        return None

def _format_delta_metric(raw_str):
    """Formats signed directional delta metrics like '0.10 L', '-0.89 G', or plain float '0.01'."""
    s = raw_str.strip()
    m = re.match(r'^([+-]?\d+\.\d+)\s*([LRGBD])?$', s, re.IGNORECASE)
    if m:
        num_str, dir_ch = m.groups()
        num_val = _parse_float(num_str)
        if num_val is None:
            return s
        if dir_ch:
            return f"{num_val:.2f} {dir_ch.upper()}"
        return num_val
    return s

def _normalize_sub_illuminant(tokens_text):
    """Maps OCR text of a sub-row to TL84-10, F02-10 (CWF), or LEDB2-10."""
    u = tokens_text.upper()
    if 'TL84' in u or '84' in u:
        return 'TL84-10'
    if 'F02' in u or 'CWF' in u or '02' in u:
        return 'F02-10 (CWF)'
    if 'LED' in u or 'B2' in u:
        return 'LEDB2-10'
    return tokens_text.strip()

def extract_overview_table(image_bytes, color_name):
    """
    Extracts the Trial Name / Illuminance / DL*..DE* / MI-(1,2)..MI-(1,4) table
    using word-level bounding boxes so columns never shift or scramble.
    """
    file_bytes = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        return pd.DataFrame()

    crop = find_overview_table_crop(img)
    if crop is None:
        return pd.DataFrame()

    # Clean green/pastel row backgrounds while preserving dark characters
    _, clean_gray = cv2.threshold(crop, 200, 255, cv2.THRESH_BINARY)
    scale = 3
    up = cv2.resize(clean_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(up, 180, 255, cv2.THRESH_BINARY)

    data = pytesseract.image_to_data(binary, config=r'--oem 3 --psm 6', output_type=pytesseract.Output.DICT)

    words = []
    for i in range(len(data['text'])):
        txt = data['text'][i].strip()
        if not txt:
            continue
        x0 = data['left'][i] / scale
        y0 = data['top'][i] / scale
        w_box = data['width'][i] / scale
        h_box = data['height'][i] / scale
        words.append({
            'text': txt,
            'x0': x0,
            'x1': x0 + w_box,
            'xc': x0 + w_box / 2.0,
            'y0': y0,
            'y1': y0 + h_box,
            'yc': y0 + h_box / 2.0,
        })

    if not words:
        return pd.DataFrame()

    # Find header words on the top row (y near top of crop)
    header_words = [w for w in words if w['yc'] < 35]
    col_centers = {
        'Trial Name': None,
        'DL*': None,
        'Da*': None,
        'Db*': None,
        'DC*': None,
        'DH*': None,
        'DE*': None,
        'MI-(1,2)': None,
        'MI-(1,3)': None,
        'MI-(1,4)': None,
    }

    for hw in header_words:
        hu = hw['text'].upper()
        if hu in ('TRIAL', 'NAME'):
            col_centers['Trial Name'] = hw['x0']
        elif 'DL' in hu:
            col_centers['DL*'] = hw['xc']
        elif 'DA' in hu:
            col_centers['Da*'] = hw['xc']
        elif 'DB' in hu:
            col_centers['Db*'] = hw['xc']
        elif 'DC' in hu:
            col_centers['DC*'] = hw['xc']
        elif 'DH' in hu:
            col_centers['DH*'] = hw['xc']
        elif 'DE' in hu:
            col_centers['DE*'] = hw['xc']
        elif '1,2' in hu or '(1,2' in hu:
            col_centers['MI-(1,2)'] = hw['xc']
        elif '1,3' in hu or '(1,3' in hu:
            col_centers['MI-(1,3)'] = hw['xc']
        elif '1,4' in hu or '(1,4' in hu:
            col_centers['MI-(1,4)'] = hw['xc']

    # Fallback column X positions if any header word had an OCR hiccup
    trial_left = col_centers['Trial Name'] if col_centers['Trial Name'] is not None else 5.0
    fallback_x = {
        'DL*': trial_left + 215,
        'Da*': trial_left + 295,
        'Db*': trial_left + 375,
        'DC*': trial_left + 455,
        'DH*': trial_left + 535,
        'DE*': trial_left + 615,
        'MI-(1,2)': trial_left + 685,
        'MI-(1,3)': trial_left + 755,
        'MI-(1,4)': trial_left + 825,
    }
    for k, v in fallback_x.items():
        if col_centers[k] is None:
            col_centers[k] = v

    metric_cols = ['DL*', 'Da*', 'Db*', 'DC*', 'DH*', 'DE*', 'MI-(1,2)', 'MI-(1,3)', 'MI-(1,4)']

    def assign_metric_col(xc):
        return min(metric_cols, key=lambda c: abs(xc - col_centers[c]))

    # Filter out header row words and group remaining words into visual rows by yc
    body_words = [w for w in words if w['yc'] >= 35]
    body_words.sort(key=lambda w: w['yc'])

    visual_rows = []
    for w in body_words:
        placed = False
        for r in visual_rows:
            if abs(w['yc'] - r['yc']) <= 9.0:
                r['words'].append(w)
                r['yc'] = sum(item['yc'] for item in r['words']) / len(r['words'])
                placed = True
                break
        if not placed:
            visual_rows.append({'yc': w['yc'], 'words': [w]})

    output_columns = [
        'Trial Name', 'Illuminance',
        'DL*', 'Da*', 'Db*', 'DC*', 'DH*', 'DE*',
        'MI-(1,2)', 'MI-(1,3)', 'MI-(1,4)'
    ]
    parsed_rows = []
    current_trial = None

    for r in visual_rows:
        r_words = sorted(r['words'], key=lambda w: w['x0'])
        # Left-side words (before DL* column) are Trial Name or sub-illuminant label
        left_cutoff = col_centers['DL*'] - 35
        left_tokens = [w['text'] for w in r_words if w['xc'] < left_cutoff]
        right_tokens = [w for w in r_words if w['xc'] >= left_cutoff]

        if not left_tokens and not right_tokens:
            continue

        left_str = " ".join(left_tokens).strip()

        # Assign right-side tokens into metric columns
        buckets = {c: [] for c in metric_cols}
        for rw in right_tokens:
            col_key = assign_metric_col(rw['xc'])
            buckets[col_key].append(rw['text'])

        # Determine if this row is a primary Trial Name row (e.g. OliveDrab_XE) or illuminant sub-row
        is_trial_row = ('_' in left_str) or (
            color_name.lower() in left_str.lower() and not any(k in left_str.upper() for k in ['TL84', 'F02', 'CWF', 'LED'])
        )

        if is_trial_row and left_str:
            current_trial = left_str.replace(' ', '_')
            trial_cell = current_trial
            illum_cell = 'D65'
        else:
            trial_cell = None
            illum_cell = _normalize_sub_illuminant(left_str) if left_str else None

        row_dict = {
            'Trial Name': trial_cell,
            'Illuminance': illum_cell,
        }

        for c in ['DL*', 'Da*', 'Db*', 'DC*', 'DH*']:
            joined = " ".join(buckets[c]).strip()
            row_dict[c] = _format_delta_metric(joined) if joined else None

        for c in ['DE*', 'MI-(1,2)', 'MI-(1,3)', 'MI-(1,4)']:
            joined = "".join(buckets[c]).strip()
            m_num = re.search(r'[+-]?\d+\.\d+', joined)
            row_dict[c] = _parse_float(m_num.group(0)) if m_num else None

        # Keep row only if at least one delta/MI metric was captured
        if any(row_dict[c] is not None for c in metric_cols):
            parsed_rows.append([row_dict[col] for col in output_columns])

    if not parsed_rows:
        return pd.DataFrame()

    return pd.DataFrame(parsed_rows, columns=output_columns)


# --- Streamlit UI ---

st.set_page_config(page_title="Spectra Batch Extractor", layout="wide")

# Load Custom Font
font_medium_b64 = get_base64_of_bin_file("NeueHaasDisplayMediu.ttf")
font_css = ""
if font_medium_b64:
    font_css = f"""
    @font-face {{
        font-family: 'NeueHaas';
        src: url(data:font/truetype;base64,{font_medium_b64}) format('truetype');
        font-weight: normal;
        font-style: normal;
    }}

    html, body, p, span, div, h1, h2, h3, h4, h5, h6,
    .stApp, .stButton, .stSelectbox, .stMarkdown, 
    .stExpander, .stSlider, .stTextInput, .stMultiSelect,
    .stMetric, .stRadio, .stMarkdown h1, .stMarkdown h2, 
    .stMarkdown h3, .stMarkdown h4, .stMarkdown h5, .stMarkdown h6 {{
        font-family: 'NeueHaas', sans-serif !important;
        font-weight: normal !important;
    }}

    .material-symbols-rounded, 
    .material-symbols-outlined, 
    .material-icons, 
    [data-testid="stIconMaterial"] {{
        font-family: "Material Symbols Rounded", "Material Icons" !important;
    }}
    """

st.markdown(f"""
    <style>
    {font_css}
    
    /* --- 1. Scoped Card Styling for Queued Colors --- */
    .color-cards-row + div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {{
        background-color: rgba(128, 128, 128, 0.08) !important;
        padding: 12px !important;
        border-radius: 8px !important;
        text-align: center !important;
        min-width: 150px !important;
    }}

    .color-cards-row + div[data-testid="stHorizontalBlock"] [data-testid="stPopover"],
    .color-cards-row + div[data-testid="stHorizontalBlock"] [data-testid="stPopover"] button {{
        width: 100% !important;
    }}

    /* --- 2. Uploader Centering with Emoji --- */
    [data-testid="stFileUploader"] label {{
        display: none !important;
    }}
    
    [data-testid="stFileUploaderDropzone"] {{
        height: 216px !important; 
        min-height: 216px !important; 
        padding: 0 !important;
    }}
    
    [data-testid="stFileUploaderDropzone"] > div {{
        height: 100% !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
    }}
    
    [data-testid="stFileUploaderDropzone"] button,
    [data-testid="stFileUploaderDropzone"] svg,
    [data-testid="stFileUploaderDropzone"] > div > span {{
        display: none !important;
    }}

    [data-testid="stFileUploaderDropzone"] > div::before {{
        content: "📤 Upload";
        font-weight: 600;
        font-size: 1.25rem;
        margin-bottom: 8px;
    }}

    [data-testid="stFileUploaderDropzone"] small {{
        margin: 0 !important;
        text-align: center !important;
    }}

    /* --- 3. Undo/Clear Buttons Alignment --- */
    div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:nth-child(2) div[data-testid="stButton"] button {{
        height: 100px !important; 
        min-height: 100px !important; 
        justify-content: flex-start !important; 
        padding-left: 24px !important; 
        width: 100% !important;
        margin: 0 !important;
    }}
    </style>
""", unsafe_allow_html=True)

st.title("Spectra Batch Extractor")
st.write("""
**Instructions:** Drag and drop **folders, images, or .zip files** into the uploader below. The box will immediately capture the files and clear itself so you can upload more.
""")

with st.expander("⚙️ Optical Text Search Parameters (Advanced)"):
    st.write("Adjust the expected wavelength range and interval if it differs from the defaults.")
    w_col1, w_col2, w_col3 = st.columns(3)
    with w_col1:
        start_wl = st.number_input("Start WL (nm)", value=360, step=10)
    with w_col2:
        end_wl = st.number_input("End WL (nm)", value=750, step=10)
    with w_col3:
        interval_wl = st.number_input("Interval (nm)", value=10, step=5)

# --- Upload & Queue Management Row ---
col_upload, col_buttons = st.columns([3, 1])

with col_upload:
    st.file_uploader(
        "Upload Screenshots (Images, Folders, or ZIP files)", 
        type=["png", "jpg", "jpeg", "zip"], 
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
        on_change=handle_upload,
        label_visibility="collapsed"
    )

with col_buttons:
    st.button("↩️ Undo Last Upload", on_click=undo_last_upload, use_container_width=True)
    st.button("🗑️ Clear All", on_click=clear_all_uploads, use_container_width=True)


# --- Permanent Queued Colors Section ---
st.write("---")
st.subheader("🎨 Queued Colors")

ui_groups = {}
total_files = 0

if st.session_state.batches:
    for batch in st.session_state.batches:
        b_id = batch['batch_id']
        all_files_in_instance = [f['name'] for f in batch['files']]
        total_files += len(batch['files'])
        
        for f in batch['files']:
            name = f['name']
            name_without_ext = name.rsplit('.', 1)[0]
            parts = name_without_ext.split(' ', 1)
            
            if len(parts) >= 2:
                color = parts[0].strip()
                material = parts[1].strip()
                if color not in ui_groups:
                    ui_groups[color] = {'relevant': set(), 'overview': None, 'instances': {}}
                
                if material.lower() == 'overview':
                    ui_groups[color]['overview'] = name
                else:
                    ui_groups[color]['relevant'].add(name)
                
                if b_id not in ui_groups[color]['instances']:
                    ui_groups[color]['instances'][b_id] = all_files_in_instance

    st.markdown('<div class="color-cards-row"></div>', unsafe_allow_html=True)
    
    if ui_groups:
        cols = st.columns(len(ui_groups), wrap=False)
        for idx, (color, data) in enumerate(ui_groups.items()):
            with cols[idx]:
                st.markdown(f"**{color}**")
                
                with st.popover(f"{len(data['relevant'])} Materials"):
                    st.write(f"**Relevant '{color}' Files:**")
                    for rf in sorted(data['relevant']):
                        st.write(f"- `{rf}`")
                    if data['overview']:
                        st.write(f"- 📊 `{data['overview']}` *(Overview)*")
                    
                    st.divider()
                    st.caption("📦 **Full Instance Upload History:**")
                    
                    for b_id, all_files in data['instances'].items():
                        with st.expander(f"Instance {b_id} ({len(all_files)} files)"):
                            files_str = ", ".join([f"`{f}`" for f in all_files])
                            st.caption(files_str)
    else:
        st.info("Files uploaded, but none match the required 'Color Material' naming format.")
else:
    st.info("The queue is currently empty. Upload files to begin.")


# --- Processing Execution & Download ---
if st.session_state.batches:
    st.write("---")
    st.write(f"📁 **Total Queue Size:** {total_files} files queued across {len(st.session_state.batches)} upload event(s).")
    
    if st.button("🚀 Process Batch Queue", use_container_width=True):
        with st.spinner("Processing queue and extracting data..."):
            color_groups = {}
            overview_groups = {}
            processed_count = 0
            skipped_count = 0
            
            all_files = [file for batch in st.session_state.batches for file in batch['files']]
            progress_bar = st.progress(0)
            
            for index, file_data in enumerate(all_files):
                filename = file_data['name']
                name_without_ext = filename.rsplit('.', 1)[0]
                parts = name_without_ext.split(' ', 1)
                
                if len(parts) < 2:
                    skipped_count += 1
                    continue
                    
                color = parts[0].strip()
                material = parts[1].strip()
                
                if material.lower() == 'overview':
                    overview_df = extract_overview_table(file_data['bytes'], color)
                    if not overview_df.empty:
                        overview_groups[color] = overview_df
                        processed_count += 1
                    else:
                        skipped_count += 1
                    progress_bar.progress((index + 1) / len(all_files))
                    continue

                col_name = 'Band' if material.lower() == 'band' else f'Housing ({material})'
                
                df, is_valid = extract_data_from_image(file_data['bytes'], start_wl, end_wl, interval_wl)
                
                if not is_valid or df.empty:
                    skipped_count += 1
                    continue
                    
                df = df.rename(columns={'Value': col_name})
                
                if color not in color_groups:
                    color_groups[color] = []
                color_groups[color].append(df)
                
                processed_count += 1
                progress_bar.progress((index + 1) / len(all_files))
            
            progress_bar.empty()
            
            all_colors = sorted(set(list(color_groups.keys()) + list(overview_groups.keys())))
            
            if not all_colors:
                st.error("No valid spectra data could be extracted from the queue.")
            else:
                st.success(f"Successfully extracted data from {processed_count} files. Ignored {skipped_count} irrelevant files.")
                
                output = io.BytesIO()
                with pd.ExcelWriter(output, engine='openpyxl') as writer:
                    for color in all_colors:
                        if color in color_groups:
                            dfs = color_groups[color]
                            merged_df = dfs[0]
                            for df in dfs[1:]:
                                merged_df = pd.merge(merged_df, df, on='WL (nm)', how='outer')
                            merged_df = merged_df.sort_values('WL (nm)').reset_index(drop=True)
                            merged_df.to_excel(writer, sheet_name=color, index=False, startrow=0, startcol=0)
                            
                            # Start Row 2 (startrow=1), 2 columns right of last reflectance column (1 blank column between)
                            if color in overview_groups:
                                overview_start_col = len(merged_df.columns) + 1
                                overview_groups[color].to_excel(
                                    writer,
                                    sheet_name=color,
                                    index=False,
                                    startrow=1,
                                    startcol=overview_start_col
                                )
                        elif color in overview_groups:
                            overview_groups[color].to_excel(
                                writer,
                                sheet_name=color,
                                index=False,
                                startrow=1,
                                startcol=0
                            )
                
                st.session_state.excel_data = output.getvalue()
                st.session_state.is_processed = True

    # Reveal filename input and download button AFTER processing is complete
    if st.session_state.is_processed and st.session_state.excel_data:
        st.write("---")
        default_filename = ", ".join(ui_groups.keys())
        
        user_filename = st.text_input("📝 Enter a name for your compiled Excel file:", value=default_filename)
        
        final_filename = user_filename.strip()
        if not final_filename.endswith(".xlsx"):
            final_filename += ".xlsx"
            
        st.download_button(
            label="📥 Download Compiled Excel File",
            data=st.session_state.excel_data,
            file_name=final_filename,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )
