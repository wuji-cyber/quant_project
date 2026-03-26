#!/bin/bash
# 量化项目运行脚本（增强版）
# 用法：./run_quant_advanced.sh [股票数量] [是否训练新模型]

# 设置默认值
STOCKS=${1:-5}            # 第一个参数：股票数量，默认5
TRAIN=${2:-"yes"}         # 第二个参数：是否训练，默认yes

# 定义颜色输出（便于查看）
GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${GREEN}==================== 量化项目运行脚本 ====================${NC}"
echo "开始时间: $(date)"
echo "使用股票数量: $STOCKS"
echo "是否训练新模型: $TRAIN"

# 进入脚本所在目录（确保路径正确）
cd "$(dirname "$0")" || exit 1
echo "当前工作目录: $(pwd)"

# 检查 main.py 是否存在
if [ ! -f "main.py" ]; then
    echo -e "${RED}错误：找不到 main.py 文件！${NC}"
    exit 1
fi

# 运行 Python 脚本，传递参数
echo -e "${GREEN}开始运行 Python 程序...${NC}"
python3 main.py --stocks "$STOCKS" --train "$TRAIN" > output.log 2>&1

# 检查运行结果
if [ $? -eq 0 ]; then
    echo -e "${GREEN}程序运行成功！输出已保存到 output.log${NC}"
else
    echo -e "${RED}程序运行失败，请查看 output.log 中的错误信息${NC}"
    exit 1
fi

echo "结束时间: $(date)"
echo -e "${GREEN}========================================================${NC}"