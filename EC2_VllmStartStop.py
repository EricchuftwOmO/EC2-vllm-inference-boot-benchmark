import boto3
import time
import subprocess
import platform
import pandas as pd
import requests
from datetime import datetime

# --- 設定區域與參數 ---
REGION = 'us-east-2'
INSTANCE_ID = 'i-0b0d13a9afe451e8c'
ITERATIONS = 10
OUTPUT_FILE = 'g6e_vllm_ec2_performance_results.xlsx'
WAIT_RUNNING_TIMEOUT = 300   # 等待 running 最多 5 分鐘
WAIT_PING_TIMEOUT = 120      # 等待 ping 最多 2 分鐘
WAIT_STOPPED_TIMEOUT = 600   # 等待 stopped 最多 10 分鐘
WAIT_VLLM_TIMEOUT = 600      # 等待 vLLM ready 最多 10 分鐘（模型載入需要時間）
VLLM_PORT = 8000
CYCLE_INTERVAL = 3           # 循環間隔秒數
# --------------------

ec2_client = boto3.client('ec2', region_name=REGION)


def is_pingable(ip):
    system = platform.system().lower()
    if system == 'windows':
        cmd = ['ping', '-n', '1', '-w', '1000', ip]
    else:
        cmd = ['ping', '-c', '1', '-W', '1', ip]
    result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return result.returncode == 0


def is_vllm_ready(ip):
    """檢查 vLLM 是否已經載入模型並可以接受推論"""
    try:
        resp = requests.get(f"http://{ip}:{VLLM_PORT}/v1/models", timeout=3)
        return resp.status_code == 200
    except (requests.ConnectionError, requests.Timeout, requests.ReadTimeout):
        return False


def wait_for_state(target_state, timeout):
    """等待 instance 進入目標狀態，超時拋出例外"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        instance = ec2_client.describe_instances(
            InstanceIds=[INSTANCE_ID]
        )['Reservations'][0]['Instances'][0]
        if instance['State']['Name'] == target_state:
            return instance
        time.sleep(1)
    raise TimeoutError(f"等待 {target_state} 超過 {timeout} 秒")


def run_test_cycle(cycle_num):
    print(f"\n======== 開始第 {cycle_num + 1} / {ITERATIONS} 次測試 ========")
    results = {
        'Cycle': cycle_num + 1,
        'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }

    # --- 階段 1：啟動 ---
    print("正在發送 Start 指令...")
    start_trigger_time = time.time()
    ec2_client.start_instances(InstanceIds=[INSTANCE_ID])

    print("等待 AWS 狀態變為 running...")
    instance = wait_for_state('running', WAIT_RUNNING_TIMEOUT)
    aws_ready_time = time.time()
    ip_address = instance.get('PublicIpAddress')
    results['Start_to_Running_Sec'] = round(aws_ready_time - start_trigger_time, 2)
    print(f"[1/3] AWS Running! 耗時: {results['Start_to_Running_Sec']}s，IP: {ip_address}")

    # --- 階段 2：Ping ---
    if not ip_address:
        print("警告：無法取得 Public IP，跳過 Ping 和 vLLM 測試")
        results['Start_to_Ping_Sec'] = None
        results['Start_to_vLLM_Ready_Sec'] = None
    else:
        print(f"等待 Ping 響應 ({ip_address})...")
        ping_ready_time = None
        deadline = start_trigger_time + WAIT_PING_TIMEOUT
        while time.time() < deadline:
            if is_pingable(ip_address):
                ping_ready_time = time.time()
                break
            print(f"等待 Ping 中... {int(time.time() - start_trigger_time)}s", end='\r')
            time.sleep(1)

        if ping_ready_time:
            results['Start_to_Ping_Sec'] = round(ping_ready_time - start_trigger_time, 2)
            print(f"[2/3] Ping Ready! 耗時: {results['Start_to_Ping_Sec']}s")
        else:
            results['Start_to_Ping_Sec'] = None
            print("警告：Ping 在時限內未響應")

        # --- 階段 3：vLLM API Ready ---
        print(f"等待 vLLM 模型載入完成 (Port {VLLM_PORT})...")
        vllm_ready_time = None
        deadline = start_trigger_time + WAIT_VLLM_TIMEOUT
        while time.time() < deadline:
            if is_vllm_ready(ip_address):
                vllm_ready_time = time.time()
                break
            elapsed = int(time.time() - start_trigger_time)
            print(f"等待 vLLM 中... {elapsed}s", end='\r')
            time.sleep(3)  # vLLM 載入慢，不需要每秒都打

        if vllm_ready_time:
            results['Start_to_vLLM_Ready_Sec'] = round(vllm_ready_time - start_trigger_time, 2)
            print(f"[3/3] vLLM Ready! 耗時: {results['Start_to_vLLM_Ready_Sec']}s")
        else:
            results['Start_to_vLLM_Ready_Sec'] = None
            print("警告：vLLM 在時限內未就緒")

    # # --- 階段 4：停止 ---
    print("正在發送 Stop 指令...")
    stop_trigger_time = time.time()
    ec2_client.stop_instances(InstanceIds=[INSTANCE_ID])

    print("等待 AWS 狀態變為 stopped...")
    wait_for_state('stopped', WAIT_STOPPED_TIMEOUT)
    results['Stop_Duration_Sec'] = round(time.time() - stop_trigger_time, 2)
    print(f"停止完成！耗時: {results['Stop_Duration_Sec']}s")

    return results


def main():
    all_data = []
    try:
        for i in range(ITERATIONS):
            instance = ec2_client.describe_instances(
                InstanceIds=[INSTANCE_ID]
            )['Reservations'][0]['Instances'][0]
            current_state = instance['State']['Name']

            if current_state != 'stopped':
                print(f"目前狀態為 {current_state}，強制停止中...")
                if current_state not in ('stopping',):
                    ec2_client.stop_instances(InstanceIds=[INSTANCE_ID])
                wait_for_state('stopped', WAIT_STOPPED_TIMEOUT)

            result = run_test_cycle(i)
            all_data.append(result)

            pd.DataFrame(all_data).to_excel(OUTPUT_FILE, index=False)
            print(f"結果已儲存至 {OUTPUT_FILE}")

            if i < ITERATIONS - 1:
                print(f"等待 {CYCLE_INTERVAL} 秒後進行下一次...")
                time.sleep(CYCLE_INTERVAL)

    except KeyboardInterrupt:
        print("\n使用者中斷測試，已保存現有資料。")
    except TimeoutError as e:
        print(f"\n錯誤：{e}")
    finally:
        if all_data:
            df = pd.DataFrame(all_data)
            print("\n--- 測試總結 ---")
            print(df.to_string(index=False))
        else:
            print("沒有收集到任何資料。")


if __name__ == "__main__":
    main()