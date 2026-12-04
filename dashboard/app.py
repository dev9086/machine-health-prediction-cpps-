"""
Industrial Machine Monitoring & Predictive Maintenance Dashboard (Streamlit + Plotly).

Reads live processed ROS 2 data exclusively from the SQLite WAL database
maintained by `dashboard_bridge` — zero hardcoded demonstration values.
"""

import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(
    page_title='Industrial Machine Monitor | ROS 2 + ESP32 + AI',
    page_icon='🏭',
    layout='wide',
    initial_sidebar_state='expanded',
)

# Dark Industrial SCADA Styling
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1120;
        color: #e2e8f0;
    }
    .kpi-card {
        background: linear-gradient(145deg, #162033, #111827);
        border: 1px solid #263449;
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 10px;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #94a3b8;
        font-weight: 700;
    }
    .kpi-value {
        font-size: 1.7rem;
        font-weight: 800;
        color: #f8fafc;
        margin-top: 4px;
    }
    .badge-normal { background:#064e3b; color:#34d399; border:1px solid #10b981; padding:4px 10px; border-radius:6px; font-weight:700; }
    .badge-warning { background:#78350f; color:#fbbf24; border:1px solid #f59e0b; padding:4px 10px; border-radius:6px; font-weight:700; }
    .badge-critical { background:#7f1d1d; color:#f87171; border:1px solid #ef4444; padding:4px 10px; border-radius:6px; font-weight:700; }
    .badge-anomalous { background:#4c1d95; color:#c4b5fd; border:1px solid #8b5cf6; padding:4px 10px; border-radius:6px; font-weight:700; }
    </style>
    """,
    unsafe_allow_html=True,
)


DEFAULT_DB_PATH = os.environ.get(
    'MACHINE_MONITOR_DB',
    os.path.join(os.getcwd(), 'data', 'machine_telemetry.db'),
)


def get_connection(db_path: str) -> Optional[sqlite3.Connection]:
    if not os.path.exists(db_path):
        return None
    try:
        db_uri = f'{Path(os.path.abspath(db_path)).as_uri()}?mode=ro'
        conn = sqlite3.connect(
            db_uri, uri=True, timeout=3.0, check_same_thread=False
        )
        conn.row_factory = sqlite3.Row
        return conn
    except sqlite3.Error:
        return None


def enqueue_ui_command(db_path: str, command: str, arg: str = '') -> bool:
    if not os.path.exists(db_path):
        return False
    try:
        conn = sqlite3.connect(db_path, timeout=3.0, check_same_thread=False)
        conn.execute('PRAGMA busy_timeout=3000')
        conn.execute(
            "INSERT INTO ui_commands (created_at, command, arg, status) VALUES (?, ?, ?, 'PENDING')",
            (time.time(), command, arg),
        )
        conn.commit()
        conn.close()
        return True
    except sqlite3.Error:
        return False


def status_badge(label: str) -> str:
    text = (label or 'UNKNOWN').upper()
    if text in ('NORMAL', 'OK', 'CONNECTED', 'CLEAR'):
        cls = 'badge-normal'
    elif text in ('WARNING', 'WARN'):
        cls = 'badge-warning'
    elif text in ('ANOMALOUS',):
        cls = 'badge-anomalous'
    else:
        cls = 'badge-critical'
    return f'<span class="{cls}">{text}</span>'


def main():
    # Sidebar Configuration
    st.sidebar.title('🏭 Industrial IoT Console')
    db_path = st.sidebar.text_input('ROS 2 SQLite Bridge Path', value=DEFAULT_DB_PATH)
    auto_refresh = st.sidebar.checkbox('Live Auto-Refresh', value=True)
    refresh_sec = st.sidebar.slider('Refresh Interval (s)', 1.0, 5.0, 1.0, 0.5)
    window_points = st.sidebar.slider('Live Plot Window (samples)', 60, 1000, 240, 30)

    st.sidebar.divider()
    st.sidebar.subheader('Operator Controls')
    if st.sidebar.button('🔄 Request Safe Alarm Reset'):
        if enqueue_ui_command(db_path, 'RESET_ALARM'):
            st.sidebar.success('Reset request sent to /machine/reset')
        else:
            st.sidebar.error('Dashboard bridge database unavailable')

    with st.sidebar.expander('Simulation Mode Fault Controls'):
        c1, c2 = st.columns(2)
        if c1.button('🔥 Cut Coolant'):
            enqueue_ui_command(db_path, 'SIM_SET_COOLANT', 'false')
        if c2.button('❄️ Restore Coolant'):
            enqueue_ui_command(db_path, 'SIM_SET_COOLANT', 'true')
        c3, c4 = st.columns(2)
        if c3.button('🔌 Drop Sensor'):
            enqueue_ui_command(db_path, 'SIM_SET_CONNECTED', 'false')
        if c4.button('🔗 Reconnect'):
            enqueue_ui_command(db_path, 'SIM_SET_CONNECTED', 'true')
        c5, c6 = st.columns(2)
        if c5.button('📳 High Vibration'):
            enqueue_ui_command(db_path, 'SIM_SET_HIGH_VIB', 'true')
        if c6.button('✅ Normal Vib'):
            enqueue_ui_command(db_path, 'SIM_SET_HIGH_VIB', 'false')
        if st.button('Reset Simulation'):
            enqueue_ui_command(db_path, 'SIM_RESET')

    # Header
    st.title('AI-Based Machine Temperature & Predictive Maintenance Monitor')
    st.caption('ESP32 Hardware Telemetry • ROS 2 Humble DDS • scikit-learn Anomaly & Trend Engine')

    conn = get_connection(db_path)
    if conn is None:
        st.warning(
            f'Waiting for ROS 2 `dashboard_bridge` database at `{db_path}`. '
            'Start the ROS 2 launch file to stream live telemetry.'
        )
        if auto_refresh:
            time.sleep(refresh_sec)
            st.rerun()
        return

    try:
        live_row = conn.execute('SELECT * FROM live_state WHERE id = 1').fetchone()
        comms_row = conn.execute('SELECT * FROM comms_state WHERE id = 1').fetchone()
        hist_df = pd.read_sql_query(
            'SELECT * FROM telemetry ORDER BY id DESC LIMIT ?',
            conn,
            params=(window_points,),
        )
        events_df = pd.read_sql_query(
            'SELECT ts_iso, severity, category, message FROM events ORDER BY id DESC LIMIT 100',
            conn,
        )
        cmds_df = pd.read_sql_query(
            'SELECT id, command, status, result_msg FROM ui_commands ORDER BY id DESC LIMIT 10',
            conn,
        )
    finally:
        conn.close()

    if live_row is None:
        st.info('Connected to bridge database, awaiting first ROS 2 telemetry state...')
        if auto_refresh:
            time.sleep(refresh_sec)
            st.rerun()
        return

    live = dict(live_row)
    comms = dict(comms_row) if comms_row is not None else {}
    if not hist_df.empty:
        hist_df = hist_df.iloc[::-1].reset_index(drop=True)

    now_ts = time.time()
    bridge_age = (now_ts - live['updated_at']) if live.get('updated_at') else float('inf')
    bridge_alive = bridge_age < 3.0

    # Parse ROS nodes
    ros_nodes = []
    if comms.get('ros_nodes_json'):
        try:
            ros_nodes = json.loads(comms['ros_nodes_json'])
        except json.JSONDecodeError:
            ros_nodes = []

    is_hardware_serial = bool(comms.get('serial_open'))
    if not bridge_alive:
        conn_label = 'BRIDGE OFFLINE'
    elif is_hardware_serial and comms.get('comm_alive'):
        conn_label = 'ESP32 CONNECTED'
    elif live.get('last_temp_rx_ts') and (now_ts - live['last_temp_rx_ts'] < 2.0):
        conn_label = 'SIMULATION STREAM'
    else:
        conn_label = 'DISCONNECTED / STALE'

    tabs = st.tabs([
        'Overview',
        'Live Monitoring',
        'Machine Learning',
        'Alarm Management',
        'Analytics',
        'Communication Monitoring',
    ])

    # ==================== 1. OVERVIEW ====================
    with tabs[0]:
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Connection</div>'
                f'<div class="kpi-value" style="font-size:1.1rem">{status_badge(conn_label)}</div></div>',
                unsafe_allow_html=True,
            )
        with col2:
            temp_val = live.get('filtered_temp_c')
            temp_str = f'{temp_val:.2f} °C' if temp_val is not None else 'N/A'
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Machine Temperature</div>'
                f'<div class="kpi-value">{temp_str}</div></div>',
                unsafe_allow_html=True,
            )
        with col3:
            vib_val = live.get('vib_rms_g', 0.0)
            vib_st = live.get('vib_status', 'STALE')
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Vibration RMS</div>'
                f'<div class="kpi-value">{vib_val:.3f} g</div>'
                f'<div style="margin-top:4px">{status_badge(vib_st)}</div></div>',
                unsafe_allow_html=True,
            )
        with col4:
            hc = live.get('health_class', 'UNKNOWN')
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Health Class</div>'
                f'<div class="kpi-value" style="font-size:1.2rem">{status_badge(hc)}</div></div>',
                unsafe_allow_html=True,
            )
        with col5:
            alarm_txt = 'ALARM ACTIVE' if live.get('alarm_active') else live.get('machine_status', 'STALE')
            fan_txt = 'ON' if live.get('fan_status') else 'OFF'
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Alarm / Cooling Fan</div>'
                f'<div class="kpi-value" style="font-size:1.1rem">{status_badge(alarm_txt)}</div>'
                f'<div style="color:#94a3b8;font-size:0.85rem;margin-top:6px">Fan: <b>{fan_txt}</b></div></div>',
                unsafe_allow_html=True,
            )

        if not hist_df.empty:
            fig_ov = go.Figure()
            fig_ov.add_trace(go.Scatter(
                x=hist_df['ts_iso'], y=hist_df['filtered_temp_c'],
                name='Filtered Temp (°C)', line=dict(color='#14b8a6', width=2.5),
            ))
            fig_ov.add_hline(y=80.0, line_dash='dash', line_color='#ef4444', annotation_text='Critical 80°C')
            fig_ov.add_hline(y=75.0, line_dash='dot', line_color='#f59e0b', annotation_text='Warning / Reset 75°C')
            fig_ov.update_layout(
                template='plotly_dark',
                paper_bgcolor='#0b1120',
                plot_bgcolor='#111827',
                height=340,
                margin=dict(l=30, r=20, t=30, b=20),
                yaxis_title='Temperature (°C)',
            )
            st.plotly_chart(fig_ov)

    # ==================== 2. LIVE MONITORING ====================
    with tabs[1]:
        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader('Real-Time Temperature & Thresholds')
            if not hist_df.empty:
                fig_t = go.Figure()
                fig_t.add_trace(go.Scatter(
                    x=hist_df['ts_iso'], y=hist_df['raw_temp_c'],
                    name='Raw Temp', line=dict(color='#64748b', width=1.2, dash='dot'),
                ))
                fig_t.add_trace(go.Scatter(
                    x=hist_df['ts_iso'], y=hist_df['filtered_temp_c'],
                    name='Filtered EMA', line=dict(color='#38bdf8', width=2.5),
                ))
                fig_t.add_hline(y=80.0, line_dash='dash', line_color='#ef4444')
                fig_t.add_hline(y=75.0, line_dash='dash', line_color='#f59e0b')
                fig_t.update_layout(
                    template='plotly_dark', paper_bgcolor='#0b1120', plot_bgcolor='#111827',
                    height=320, margin=dict(l=20, r=20, t=20, b=20),
                )
                st.plotly_chart(fig_t)

        with c_right:
            st.subheader('Actual vs. Predicted Temperature (+1m, +3m, +5m)')
            fig_p = go.Figure()
            if not hist_df.empty:
                fig_p.add_trace(go.Scatter(
                    x=hist_df['ts_iso'], y=hist_df['filtered_temp_c'],
                    name='Actual Filtered', line=dict(color='#14b8a6', width=2.2),
                ))
                fig_p.add_trace(go.Scatter(
                    x=hist_df['ts_iso'], y=hist_df['pred_1min_c'],
                    name='Predicted (+1 min)', line=dict(color='#f59e0b', width=2, dash='dash'),
                ))
            fig_p.update_layout(
                template='plotly_dark', paper_bgcolor='#0b1120', plot_bgcolor='#111827',
                height=320, margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_p)

        st.subheader('Vibration Trend (RMS & Peak Acceleration)')
        if not hist_df.empty:
            fig_v = go.Figure()
            fig_v.add_trace(go.Scatter(
                x=hist_df['ts_iso'], y=hist_df['vib_rms_g'],
                name='RMS Accel (g)', line=dict(color='#38bdf8', width=2),
            ))
            fig_v.add_trace(go.Scatter(
                x=hist_df['ts_iso'], y=hist_df['vib_peak_g'],
                name='Peak Accel (g)', line=dict(color='#f97316', width=1.5),
            ))
            fig_v.add_hline(y=0.15, line_dash='dot', line_color='#f59e0b', annotation_text='Warn 0.15g')
            fig_v.add_hline(y=0.35, line_dash='dash', line_color='#ef4444', annotation_text='Crit 0.35g')
            fig_v.update_layout(
                template='plotly_dark', paper_bgcolor='#0b1120', plot_bgcolor='#111827',
                height=280, margin=dict(l=20, r=20, t=20, b=20), yaxis_title='Acceleration (g)',
            )
            st.plotly_chart(fig_v)

        ts_temp = live.get('last_temp_rx_ts')
        ts_vib = live.get('last_vib_rx_ts')
        st.caption(
            f"Last Temperature RX: {time.strftime('%H:%M:%S', time.localtime(ts_temp)) if ts_temp else 'Never'} | "
            f"Last Vibration RX: {time.strftime('%H:%M:%S', time.localtime(ts_vib)) if ts_vib else 'Never'} | "
            f"Bridge Update: {live.get('updated_iso', 'N/A')}"
        )

    # ==================== 3. MACHINE LEARNING ====================
    with tabs[2]:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric('Anomaly Detected', 'YES' if live.get('is_anomaly') else 'NO')
        m2.metric('Isolation Forest Score', f"{live.get('anomaly_score', 0.0):.4f}")
        p1 = live.get('pred_1min_c')
        p3 = live.get('pred_3min_c')
        p5 = live.get('pred_5min_c')
        pred_ready_vals = p1 is not None and p3 is not None and p5 is not None
        m3.metric(
            'Predicted (+1m / +3m / +5m)',
            f"{float(p1):.1f} / {float(p3):.1f} / {float(p5):.1f} °C" if pred_ready_vals else 'N/A',
        )
        m4.metric('Health Classification', live.get('health_class', 'UNKNOWN'))

        ml_extra = {}
        if live.get('ml_extra_json'):
            try:
                ml_extra = json.loads(live['ml_extra_json'])
            except (TypeError, json.JSONDecodeError):
                ml_extra = {}

        st.subheader('10-Reading Sliding Window Preprocessing (Live ROS 2 Stream)')
        w1, w2, w3, w4 = st.columns(4)
        w1.metric('Temp Avg (10)', f"{ml_extra.get('temp_avg_10_c', 0.0):.3f} °C")
        w2.metric('Temp RMS (10)', f"{ml_extra.get('temp_rms_10_c', 0.0):.3f} °C")
        w3.metric('Vib Avg (10)', f"{ml_extra.get('vib_avg_10_g', 0.0):.5f} g")
        w4.metric('Vib RMS (10)', f"{ml_extra.get('vib_rms_10_g', 0.0):.5f} g")

        retrain_info = ml_extra.get('adaptive_retrain') or {}
        if retrain_info:
            st.subheader('Adaptive SQLite Database & Continuous Retraining')
            pending = int(retrain_info.get('db_pending_retrain', 0))
            limit = max(1, int(retrain_info.get('retrain_sample_limit', 500)))
            r1, r2, r3, r4 = st.columns(4)
            r1.metric('Total DB Readings', int(retrain_info.get('db_total_readings', 0)))
            r2.metric('Pending for Next Retrain', f'{pending} / {limit}')
            r3.metric('Completed Retrains', int(retrain_info.get('retrain_count', 0)))
            r4.metric('Retraining Active', 'YES' if retrain_info.get('retraining_in_progress') else 'IDLE')
            st.progress(min(1.0, pending / limit), text=f'Retrain Buffer Progress: {pending}/{limit} readings')

        st.info(
            f"**Model Status:** {'Loaded scikit-learn models' if live.get('model_ready') else 'Heuristic fallback'} | "
            f"**Training Data Source:** `{live.get('model_source', 'UNKNOWN')}`\n\n"
            f"**Scientific Notice:** {live.get('model_disclaimer', '')} "
            "Temperature-only readings cannot reliably diagnose mechanical failures; "
            "Isolation Forest combines thermal slopes with MPU6050 vibration features."
        )

    # ==================== 4. ALARM MANAGEMENT ====================
    with tabs[3]:
        a_col1, a_col2 = st.columns([1, 2])
        with a_col1:
            st.subheader('Alarm & Reset Controls')
            st.markdown(f"**Current Status:** {status_badge(live.get('machine_status', 'STALE'))}", unsafe_allow_html=True)
            st.markdown(f"**Thermocouple:** {'OK' if comms.get('tc_ok') else 'DISCONNECTED / SIM'}")
            if st.button('Execute Safe Reset (/machine/reset)', type='primary'):
                enqueue_ui_command(db_path, 'RESET_ALARM')
                st.toast('Sent /machine/reset request')
            if not cmds_df.empty:
                st.write('Recent Reset / Control Responses:')
                st.dataframe(cmds_df, hide_index=True)

        with a_col2:
            st.subheader('Alarm, Warning & Disconnection Event Log')
            if not events_df.empty:
                st.dataframe(events_df, hide_index=True, height=380)
            else:
                st.write('No events logged yet.')

    # ==================== 5. ANALYTICS ====================
    with tabs[4]:
        conn_full = get_connection(db_path)
        full_df = pd.DataFrame()
        if conn_full is not None:
            try:
                full_df = pd.read_sql_query('SELECT * FROM telemetry ORDER BY id ASC', conn_full)
            finally:
                conn_full.close()

        if full_df.empty:
            st.info('No historical telemetry recorded yet.')
        else:
            temps_num = pd.to_numeric(full_df['filtered_temp_c'], errors='coerce').dropna()
            vibs_num = pd.to_numeric(full_df['vib_rms_g'], errors='coerce').dropna()
            s1, s2, s3, s4 = st.columns(4)
            s1.metric('Recorded Samples', len(full_df))
            s2.metric('Max Temp (°C)', f"{temps_num.max():.2f}" if not temps_num.empty else 'N/A')
            s3.metric('Min Temp (°C)', f"{temps_num.min():.2f}" if not temps_num.empty else 'N/A')
            s4.metric('Max Vibration RMS (g)', f"{vibs_num.max():.4f}" if not vibs_num.empty else 'N/A')

            st.subheader('Operating Condition Summary')
            summary_counts = full_df['health_class'].value_counts().reset_index()
            summary_counts.columns = ['Health Condition', 'Sample Count']
            st.dataframe(summary_counts, hide_index=True)

            csv_bytes = full_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label='📥 Export Full Historical Telemetry CSV',
                data=csv_bytes,
                file_name='machine_telemetry_export.csv',
                mime='text/csv',
            )

    # ==================== 6. COMMUNICATION MONITORING ====================
    with tabs[5]:
        cm1, cm2, cm3, cm4 = st.columns(4)
        cm1.metric('ESP32 Serial Port Open', 'YES' if comms.get('serial_open') else 'NO')
        cm2.metric('Serial Link Alive', 'YES' if comms.get('comm_alive') else 'NO')
        rx_age = comms.get('last_rx_age_s')
        cm3.metric('Last Message Age', f'{rx_age:.2f} s' if rx_age is not None else 'N/A')
        timeout_flag = (rx_age is not None and rx_age > 1.0) or (live.get('machine_status') == 'STALE')
        cm4.metric('Timeout Indicator', 'TIMEOUT / STALE' if timeout_flag else 'OK')

        st.write(
            f"**Thermocouple:** `tc_ok={bool(comms.get('tc_ok'))}` (`{comms.get('tc_err', '')}`) | "
            f"**MPU6050:** `mpu_ok={bool(comms.get('mpu_ok'))}` | "
            f"**Valid Frames:** `{comms.get('rx_valid_count', 0)}` | "
            f"**Invalid Frames:** `{comms.get('rx_invalid_count', 0)}`"
        )
        st.write(f"**Diagnostics:** {comms.get('esp32_diag_msg', 'N/A')}")
        st.subheader('Active ROS 2 Nodes Discovered')
        st.write(ros_nodes if ros_nodes else 'No ROS 2 nodes reported yet.')

    if auto_refresh:
        time.sleep(refresh_sec)
        st.rerun()


if __name__ == '__main__':
    main()
