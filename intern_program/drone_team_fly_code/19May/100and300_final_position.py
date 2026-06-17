# log→飛行開始　
import time
import threading
import sys
import ast
import os

# ログ
import logging

from threading import Timer

import cflib.crtp
from cflib.crazyflie.swarm import CachedCfFactory
from cflib.crazyflie.swarm import Swarm
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.localization import Localization
from cflib.utils import uri_helper


# ==============================
# Emergency Stop フラグ（スレッド間共有）
# ==============================
emergency_stop_flag = threading.Event()

# ==============================
# ★ Approach Barrier
#   โดรน 2 ตัวจะหยุดรอกันที่จุด Approach ก่อนลง Drape พร้อมกัน
#   APPROACH_Z_THRESHOLD: ค่า z (m) ที่ถือว่าถึง approach point
#   ตั้งให้ใกล้กับ approach z = 1.480m
# ==============================
APPROACH_Z_THRESHOLD = 1.47   # m  (approach z = 1.480m)
APPROACH_WAIT        = 2.0    # s  รอหลัง barrier ก่อนลง drape
approach_barrier = threading.Barrier(2)  # รอให้ครบ 2 ตัวก่อน


def emergency_stop_all(swarm):
    """
    全ドローンに Emergency Stop を送信する。
    Localization.EMERGENCY_STOP でモーターを即切断。
    """
    print("\n!!! EMERGENCY STOP TRIGGERED !!!")
    def _stop(scf: SyncCrazyflie):
        try:
            scf.cf.loc.send_emergency_stop()
        except Exception:
            pass
        try:
            scf.cf.high_level_commander.stop()
        except Exception:
            pass
    try:
        swarm.parallel_safe(_stop)
    except Exception as e:
        print(f"Emergency stop error: {e}")
    print("Emergency stop sent to all drones.")


def keyboard_listener(swarm):
    """
    バックグラウンドスレッドでキー入力を監視。
    'e' キーが押されたら emergency_stop_flag をセットし、
    emergency_stop_all を呼び出す。
    """
    print(">>> Press 'e' + Enter for EMERGENCY STOP <<<")
    while not emergency_stop_flag.is_set():
        try:
            key = input()
            if key.strip().lower() == 'e':
                emergency_stop_flag.set()
                emergency_stop_all(swarm)
                break
        except EOFError:
            break


# ==============================
# Z軸 PID チューニング（負荷補償）
# ==============================
# Crazyflie の Cascaded PID 構造:
#   posCtlPid (位置→速度) → velCtlPid (速度→推力) → attitude → rate
#
# 負荷がある時に高さが足りない原因:
#   Z 軸の積分ゲイン (Ki) が小さいため推力不足を補いきれない
#
# 調整方法:
#   STEP 1: POS_Z_KI_LOAD を 0.5 → 1.0 → 2.0 と増やして試す
#   STEP 2: まだ足りなければ VEL_Z_KI_LOAD を 15 → 20 → 25 と増やす
#   STEP 3: オーバーシュートや振動が出たら値を下げる
# ==============================

# --- 負荷あり（up/carry フェーズ）での Z PID gains ---
POS_Z_KP_LOAD = 2.0    # posCtlPid.zKp  (default ~2.0)
POS_Z_KI_LOAD = 0.0    # posCtlPid.zKi  (default ~0.0、ここを増やすと高さ維持力UP)
POS_Z_KD_LOAD = 0.0    # posCtlPid.zKd  (default ~0.0)

VEL_Z_KP_LOAD = 25.0   # velCtlPid.wzKp (default ~25.0)
VEL_Z_KI_LOAD = 15.0   # velCtlPid.wzKi (default ~15.0、ここを増やすと推力UP)
VEL_Z_KD_LOAD = 0.0    # velCtlPid.wzKd (default ~0.0)

# 元の値を保存する辞書（URI ごと）
original_pid = {}


def read_pid_params(scf: SyncCrazyflie):
    uri = scf.cf.link_uri
    params_to_read = [
        'posCtlPid.zKp', 'posCtlPid.zKi', 'posCtlPid.zKd',
        'velCtlPid.vzKp', 'velCtlPid.vzKi', 'velCtlPid.vzKd', # Updated names
    ]
    original_pid[uri] = {}
    for param in params_to_read:
        val = scf.cf.param.get_value(param)
        original_pid[uri][param] = val
        print(f"[{uri}] Original {param} = {val}")
    time.sleep(0.2)


def apply_load_pid(scf: SyncCrazyflie):
    uri = scf.cf.link_uri
    # ... print statement
    scf.cf.param.set_value('posCtlPid.zKp', str(POS_Z_KP_LOAD))
    scf.cf.param.set_value('posCtlPid.zKi', str(POS_Z_KI_LOAD))
    scf.cf.param.set_value('posCtlPid.zKd', str(POS_Z_KD_LOAD))
    scf.cf.param.set_value('velCtlPid.vzKp', str(VEL_Z_KP_LOAD)) # Updated
    scf.cf.param.set_value('velCtlPid.vzKi', str(VEL_Z_KI_LOAD)) # Updated
    scf.cf.param.set_value('velCtlPid.vzKd', str(VEL_Z_KD_LOAD)) # Updated
    time.sleep(0.3)
    print(f"[{uri}] Load PID applied.")


def restore_original_pid(scf: SyncCrazyflie):
    """
    元の PID 値に戻す。
    landing の直前に swarm.parallel_safe(restore_original_pid) で呼ぶ。
    """
    uri = scf.cf.link_uri
    if uri not in original_pid:
        print(f"[{uri}] No saved PID to restore.")
        return
    print(f"[{uri}] Restoring original PID gains...")
    for param, val in original_pid[uri].items():
        scf.cf.param.set_value(param, str(val))
    time.sleep(0.3)
    print(f"[{uri}] PID restored.")


# ==============================
# LED
# ==============================
def activate_led_bit_mask(scf: SyncCrazyflie):
    scf.cf.param.set_value('led.bitmask', 255)


def deactivate_led_bit_mask(scf: SyncCrazyflie):
    scf.cf.param.set_value('led.bitmask', 0)


def light_check(scf: SyncCrazyflie):
    activate_led_bit_mask(scf)
    time.sleep(2)
    deactivate_led_bit_mask(scf)
    time.sleep(2)


def take_off(scf: SyncCrazyflie):
    # ★ Position mode: arm motor เท่านั้น ไม่ขึ้น 1.48m
    # position sequence เริ่มจาก z=ตำแหน่งจริงบนพื้น (เช่น 0.2m)
    # ถ้า takeoff(1.48) แล้ว go_to(0.2, 0.2, 0.0) จะดิ่งลงพื้นทันที
    commander = scf.cf.high_level_commander
    commander.takeoff(0.05, 1.5)   # arm only
    time.sleep(1.5)


def land(scf: SyncCrazyflie):
    if emergency_stop_flag.is_set():
        return
    commander = scf.cf.high_level_commander
    commander.land(0.0, 2.0)
    time.sleep(2)
    commander.stop()


def run_square_sequence(scf: SyncCrazyflie):
    box_size = 1.0
    flight_time = 3.0
    commander = scf.cf.high_level_commander

    commander.go_to(box_size, 0, 0, 0, flight_time, relative=True)
    time.sleep(flight_time)

    commander.go_to(0, box_size, 0, 0, flight_time, relative=True)
    time.sleep(flight_time)

    commander.go_to(-box_size, 0, 0, 0, flight_time, relative=True)
    time.sleep(flight_time)

    commander.go_to(0, -box_size, 0, 0, flight_time, relative=True)
    time.sleep(flight_time)


uris = {
    'radio://0/80/2M/E7E7E7E7E6',
    'radio://0/80/2M/E7E7E7E7E7',
}

logging.basicConfig(level=logging.ERROR)

# ==============================
# Log Real flight path 
# ==============================
LOG_DIR = r"/home/drone/drone_porsche/drone_new/19May/LogFile"

# Mapping: Drone URI →  Name Log File
URI_TO_LOGFILE = {
    'E7E7E7E7E7': 'LogE7_2026_05_19_Test10.txt',  # Drone E7
    'E7E7E7E7E6': 'LogE6_2026_05_19_Test10.txt',  # Drone E6
}

# Dictionary contain file handle separate URI
_log_file_handles: dict = {}
_log_file_lock = threading.Lock()

import os

def get_log_file(uri: str):
    """คืน file handle ของ Log ไฟล์ที่ตรงกับ URI โดรนตัวนั้น"""
    with _log_file_lock:
        if uri not in _log_file_handles:
            # หา key สุดท้าย (address) จาก URI เช่น 'E7E7E7E7E7'
            addr = uri.split('/')[-1].upper()
            filename = URI_TO_LOGFILE.get(addr, f'Log_{addr}.txt')
            os.makedirs(LOG_DIR, exist_ok=True)
            filepath = os.path.join(LOG_DIR, filename)
            f = open(filepath, 'w', encoding='utf-8')
            # เขียน Header
            f.write(f'# Flight Log - URI: {uri}\n')
            f.write(f'# File: {filename}\n')
            f.write('# timestamp, x, y, z, roll, pitch, yaw\n')
            f.flush()
            _log_file_handles[uri] = f
            print(f'[LOG] Opened log file: {filepath}')
        return _log_file_handles[uri]


def close_all_log_files():
    """ปิด Log ไฟล์ทั้งหมด — เรียกหลังการบินเสร็จ"""
    with _log_file_lock:
        for uri, f in _log_file_handles.items():
            try:
                f.close()
                print(f'[LOG] Closed log file for {uri}')
            except Exception as e:
                print(f'[LOG] Error closing log file for {uri}: {e}')
        _log_file_handles.clear()


position_estimate = [0, 0, 0, 0, 0, 0]

def log_pos_callback(timestamp, data, logconf):
    uri = logconf.name  # ตั้งค่าไว้ใน start_position_logging ให้ใช้ URI เป็นชื่อ
    x     = data['stateEstimate.x']
    y     = data['stateEstimate.y']
    z     = data['stateEstimate.z']
    roll  = data['stabilizer.roll']
    pitch = data['stabilizer.pitch']
    yaw   = data['stabilizer.yaw']

    # แสดงผลใน Terminal
    print(f'[{timestamp}][{uri}]: x={x:.4f} y={y:.4f} z={z:.4f} '
          f'roll={roll:.4f} pitch={pitch:.4f} yaw={yaw:.4f}')

    # บันทึกลงไฟล์ Log
    try:
        log_file = get_log_file(uri)
        log_file.write(f'{timestamp},{x:.6f},{y:.6f},{z:.6f},'
                       f'{roll:.6f},{pitch:.6f},{yaw:.6f}\n')
        log_file.flush()
    except Exception as e:
        print(f'[LOG] Write error for {uri}: {e}')

    global position_estimate
    position_estimate[0] = x
    position_estimate[1] = y
    position_estimate[2] = z
    position_estimate[3] = roll
    position_estimate[4] = pitch
    position_estimate[5] = yaw

def start_position_logging(scf):
    logconf = LogConfig(name=scf.cf.link_uri, period_in_ms=100)
    logconf.add_variable('stateEstimate.x', 'float')
    logconf.add_variable('stateEstimate.y', 'float')
    logconf.add_variable('stateEstimate.z', 'float')
    logconf.add_variable('stabilizer.roll', 'float')
    logconf.add_variable('stabilizer.pitch', 'float')
    logconf.add_variable('stabilizer.yaw', 'float')
    scf.cf.log.add_config(logconf)
    logconf.data_received_cb.add_callback(log_pos_callback)
    logconf.start()

# ==============================
# ★ Position ファイル設定
#   Simulation の convert_to_position() が出力したファイル
#   座標 = Lighthouse world frame (mm→m 変換済み)
# ==============================
POSITION_FILE_DRONE1 = r"/home/drone/drone_porsche/drone_new/savefile/Drone1_position_2026_05_19_Test8.txt"
POSITION_FILE_DRONE2 = r"/home/drone/drone_porsche/drone_new/savefile/Drone2_position_2026_05_19_Test8.txt"


def load_position_sequence(filepath):
    """
    フォーマット: (x, y, z, duration),  単位 m  Lighthouse world frame
    """
    sequence = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip().rstrip(',')
            if not line:
                continue
            try:
                row = ast.literal_eval(line)
                sequence.append(tuple(float(v) for v in row))
            except Exception as e:
                print(f"[WARN] skip: {line!r}  ({e})")
    print(f"[INFO] {os.path.basename(filepath)}: {len(sequence)} points loaded")
    return sequence


sequence1 = load_position_sequence(POSITION_FILE_DRONE1)
sequence2 = load_position_sequence(POSITION_FILE_DRONE2)

seq_args = {
    'radio://0/80/2M/E7E7E7E7E7': [sequence1],
    'radio://0/80/2M/E7E7E7E7E6': [sequence2],
}



def run_sequence(scf: SyncCrazyflie, sequence):
    cf = scf.cf
    barrier_passed = False   # ★ ติดตามว่าผ่าน barrier แล้วหรือยัง

    for arguments in sequence:
        if emergency_stop_flag.is_set():
            print(f"[{cf.link_uri}] Sequence aborted due to emergency stop.")
            return

        commander = scf.cf.high_level_commander
        x, y, z = arguments[0], arguments[1], arguments[2]
        duration = arguments[3]

        # ★ เช็ค Approach Barrier
        #   เมื่อถึง point แรกที่ z >= APPROACH_Z_THRESHOLD
        #   หยุดรอโดรนอีกตัวให้มาถึง approach ด้วย แล้วค่อยลงพร้อมกัน
        if not barrier_passed and z >= APPROACH_Z_THRESHOLD:
            print(f"[{cf.link_uri}] Reached approach z={z:.4f}m — waiting for other drone...")
            try:
                approach_barrier.wait(timeout=30.0)   # รอสูงสุด 30 วินาที
                print(f"[{cf.link_uri}] Both drones at approach — hovering {APPROACH_WAIT}s...")
                time.sleep(APPROACH_WAIT)              # รอ 2 วินาทีให้นิ่งก่อนลง
            except threading.BrokenBarrierError:
                print(f"[{cf.link_uri}] Barrier broken — continuing without sync.")
            barrier_passed = True

        print('Setting position {} to cf {}'.format((x, y, z), cf.link_uri))
        commander.go_to(x, y, z, 0, duration, relative=False)  # ★ absolute position

        elapsed = 0.0
        while elapsed < duration:
            if emergency_stop_flag.is_set():
                print(f"[{cf.link_uri}] Sequence aborted during go_to.")
                return
            time.sleep(0.1)
            elapsed += 0.1


if __name__ == '__main__':
    cflib.crtp.init_drivers()
    factory = CachedCfFactory(rw_cache='./cache')

    with Swarm(uris, factory=factory) as swarm:
        print('Connected to Crazyflies')

        kb_thread = threading.Thread(
            target=keyboard_listener,
            args=(swarm,),
            daemon=True
        )
        kb_thread.start()

        swarm.parallel_safe(light_check)
        print('Light check done')

        swarm.reset_estimators()
        print('Estimators have been reset')

        # Step 1: 現在の PID 値を読み取り保存
        swarm.parallel_safe(read_pid_params)

        swarm.parallel_safe(start_position_logging)

        swarm.parallel_safe(take_off)
        swarm.parallel_safe(run_sequence, args_dict=seq_args)

        if not emergency_stop_flag.is_set():
            # Step 2: up/carry フェーズ前に負荷補償 PID を適用
            swarm.parallel_safe(apply_load_pid)

            # ここに up/carry のシーケンスを追加する
            # 例: swarm.parallel_safe(run_sequence, args_dict=carry_args)

            # Step 3: landing 前に PID を元に戻す
            swarm.parallel_safe(restore_original_pid)

            swarm.parallel_safe(land)
        else:
            print("Landing skipped due to emergency stop.")

    # ปิด Log ไฟล์หลังการบินเสร็จสิ้น
    close_all_log_files()
    print(f'[LOG] All log files saved to: {LOG_DIR}')
