# 要统计的模式
pattern = "--1---"
# 日志文件路径
log_file = "E:\\SCI论文撰写\\python化\\script\\log.txt"

try:
    # 打开并读取日志文件内容
    with open(log_file, 'r', encoding='utf-8') as file:
        log_content = file.read()
    
    # 方法1：直接统计整个文件中模式出现的总次数
    total_count = log_content.count(pattern)
    
    # 方法2：按行统计（每行最多计数1次）
    line_count = 0
    lines = log_content.split('\n')
    # 重新定位文件指针到开头，以便按行读取
    # file.seek(0)
    for line in lines:
        if pattern in line:
            line_count += 1
    
    print(f"日志文件 '{log_file}' 中：")
    print(f"方法1（总出现次数）：'{pattern}' 共出现 {total_count} 次")
    print(f"方法2（出现的行数）：'{pattern}' 出现在 {line_count} 行中")

except FileNotFoundError:
    print(f"错误：找不到文件 '{log_file}'，请检查文件路径是否正确")
except Exception as e:
    print(f"读取文件时发生错误：{str(e)}")
    