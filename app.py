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
    Locates 'Trial Name' as the top-left origin, traces down to the thin horizontal
    black bounding-box border line, and sets the right edge past 'MI-(1,4)'.
    Returns a clean binarized grayscale crop of the table, or None if not found.
    """
    h, w = img.shape[:2]
    # Search the main data region (excluding top toolbar and bottom graph)
    search_x0 = int(w * 0.15)
    search_y0 = int(h * 0.25)
    search_x1 = int(w * 0.85)
    search_y1 = int(h * 0.82)

    roi = img[search_y0:search_y1, search_x0:search_x1]
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # Remove colored highlight fills (e.g., green selection bar) by thresholding high luminance
    _, roi_clean = cv2.threshold(roi_gray, 200, 255, cv2.THRESH_BINARY)

    # Upscale 2x for reliable word-level bounding boxes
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
        wh = data['height'][i] // scale

        # Locate "Trial" (followed by "Name") as origin
        if word.upper() == 'TRIAL':
            next_word = data['text'][i + 1].strip().upper() if i + 1 < n_boxes else ''
            if 'NAME' in next_word or origin_x is None:
                origin_x = max(search_x0, wx - 12)
                origin_y = max(search_y0, wy - 8)

        # Locate the rightmost header column "MI-(1,4)" (or any MI-(1,x))
        if 'MI-(1,4)' in word.upper() or re.search(r'MI-\(1,\d+\)', word.upper()):
            candidate_right = wx + ww + 25
            if right_x is None or candidate_right > right_x:
                right_x = candidate_right

    if origin_x is None or origin_y is None:
        return None

    # Fallback right boundary if MI-(1,4) had minor OCR punctuation variance
    if right_x is None or right_x <= origin_x + 200:
        right_x = min(w - 10, origin_x + int(w * 0.42))
    else:
        right_x = min(w - 10, right_x)

    # Trace downward from origin_y + 25px to find the thin horizontal black bounding box line
    full_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bottom_y = None
    scan_width = right_x - origin_x
    for y in range(origin_y + 30, min(h - 10, int(h * 0.85))):
        dark_pixels = np.sum(full_gray[y, origin_x:right_x] < 185)
        if dark_pixels > scan_width * 0.75:
            bottom_y = y
            break

    if bottom_y is None:
        bottom_y = min(h - 10, int(h * 0.74))

    table_crop = full_gray[origin_y:bottom_y, origin_x:right_x]
    if table_crop.size == 0:
        return None

    # Upscale 3x and strip green selection highlight (light green has grayscale ~225, text is < 140)
    table_up = cv2.resize(table_crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    _, table_bin = cv2.threshold(table_up, 195, 255, cv2.THRESH_BINARY)
    return table_bin

def is_valid_overview_image(image_bytes):
    """Screens an Overview screenshot during upload by locating the Trial Name table."""
    file_bytes = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        return False
    crop = find_overview_table_crop(img)
    return crop is not None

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

def parse_float_safe(val_str):
    try:
        return float(val_str.replace(',', '.'))
    except ValueError:
        return val_str

def normalize_illuminant(raw_illum):
    """Standardizes OCR output for the 4 known illuminants."""
    u = raw_illum.upper().replace(' ', '')
    if 'TL84' in u:
        return 'TL84-10'
    if 'F02' in u or 'CWF' in u:
        return 'F02-10 (CWF)'
    if 'LEDB2' in u or 'LED' in u:
        return 'LEDB2-10'
    return raw_illum.strip()

def extract_overview_table(image_bytes, color_name):
    """Extracts the Trial Name / DE* / MI table from a '<Color> Overview' screenshot."""
    file_bytes = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if img is None:
        return pd.DataFrame()

    table_bin = find_overview_table_crop(img)
    if table_bin is None:
        return pd.DataFrame()

    text = pytesseract.image_to_string(table_bin, config=r'--oem 3 --psm 6')
    lines = [line.strip() for line in text.split('\n') if line.strip()]

    columns = ['Trial Name', 'Illuminance', 'DL*', 'Da*', 'Db*', 'DC*', 'DH*', 'DE*', 'MI-(1,2)', 'MI-(1,3)', 'MI-(1,4)']
    rows = []

    # Matches: DL*, Da*, Db*, DC*, DH* (each with optional L/R/G/B/D), followed by DE* and optional MI floats
    metrics_pattern = re.compile(
        r'([+-]?\d+\.\d+\s*[LRGBD]?)\s+'      # DL*
        r'([+-]?\d+\.\d+\s*[LRGBD]?)\s+'      # Da*
        r'([+-]?\d+\.\d+\s*[LRGBD]?)\s+'      # Db*
        r'([+-]?\d+\.\d+\s*[LRGBD]?)\s+'      # DC*
        r'([+-]?\d+\.\d+\s*[LRGBD]?)\s+'      # DH*
        r'(\d+\.\d+)'                         # DE*
        r'(.*)$'                              # Optional MI-(1,2), MI-(1,3), MI-(1,4)
    )

    def clean_metric(s):
        s = s.strip()
        s = re.sub(r'([+-]?\d+\.\d+)([LRGBD])', r'\1 \2', s)
        parts = s.split()
        try:
            num = float(parts[0])
            if num == 0.0:
                return 0.0
        except ValueError:
            pass
        return s

    for line in lines:
        if 'TRIAL NAME' in line.upper() or 'DL*' in line.upper():
            continue

        m = metrics_pattern.search(line)
        if not m:
            continue

        prefix = line[:m.start()].strip()
        dl, da, db, dc, dh, de_str, trailing = m.groups()

        dl_c = clean_metric(dl)
        da_c = clean_metric(da)
        db_c = clean_metric(db)
        dc_c = clean_metric(dc)
        dh_c = clean_metric(dh)
        de_val = parse_float_safe(de_str)

        mi_vals = [parse_float_safe(x) for x in re.findall(r'\d+\.\d+', trailing)]
        while len(mi_vals) < 3:
            mi_vals.append(None)
        mi_vals = mi_vals[:3]

        # Primary trial row (<ColorName>_<MaterialName>) has D65 illuminance + MI values
        is_sub_illuminant = any(k in prefix.upper() for k in ['TL84', 'F02', 'CWF', 'LED'])
        if not is_sub_illuminant and ('_' in prefix or prefix.lower().startswith(color_name.lower())):
            trial_name = prefix.replace(' ', '_')
            illuminance = 'D65'
        else:
            trial_name = None
            illuminance = normalize_illuminant(prefix)
            mi_vals = [None, None, None]

        rows.append([trial_name, illuminance, dl_c, da_c, db_c, dc_c, dh_c, de_val] + mi_vals)

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows, columns=columns)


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
                
                # Handle "<Color> Overview" files separately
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
                            
                            # Place Overview table on Row 2 (startrow=1), 2 columns right of last reflectance col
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
