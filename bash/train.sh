# 进入主目录下的 vision_yolo 文件夹，~ 表示当前用户的主目录。
cd ~/vision_yolo
# 显示我当前所在目录的绝对路径。
pwd
# 列出 dataset/images/train 下的所有文件。-l 显示权限、大小等详细信息，-a 包括隐藏文件，-h 用 K、M 等单位显示大小。
ls -lah dataset/images/train
# 在指定文件夹 dataset/images 和它的子目录中找到 jpg 格式的文件，| 把结果交给 wc -l 数行数，显示找到了多少张。
find dataset/images -name "*.jpg" | wc -l

# 在当前位置创建 runs/logs 和 backup 两个目录。-p 表示如果缺少上级目录 runs 就一起创建，目录已经存在也可以继续。
mkdir -p runs/logs backup
# 把 dataset/data.yaml 复制到 backup 文件夹，副本叫 data_backup.yaml。
cp dataset/data.yaml backup/data_backup.yaml
# 把 backup 下的 data_backup.yaml 移到 runs/logs 文件夹。
mv backup/data_backup.yaml runs/logs/
# 删掉 runs/logs 目录下的 data_backup.yaml。
rm runs/logs/data_backup.yaml

# 给 scripts/train.sh 增加执行权限（+x），使它可以作为程序直接运行。
chmod +x scripts/train.sh
# 运行当前目录下的训练脚本。> 把正常输出写入 runs/logs/train.log，文件已存在时会覆盖原内容。2>&1 把错误信息也写到同一个日志里。
./scripts/train.sh > runs/logs/train.log 2>&1
# 看 runs/logs/train.log 末尾的二十行，-n 20 指定显示的行数。
tail -n 20 runs/logs/train.log
# 用 -f 跟踪显示 runs/logs/train.log 末尾新增加的行，按 Ctrl+C 退出查看。
tail -f runs/logs/train.log
# 在 runs/logs/train.log 中找含小写 error 的行，-n 会一起显示行号。
grep -n "error" runs/logs/train.log
# 输出 train finished，>> 把这行文字追加到 runs/logs/train.log 末尾，保留原来的内容。
echo "train finished" >> runs/logs/train.log

# ps aux 列出系统进程，包括其他用户的进程、没有终端的进程，以及用户和资源占用等信息。
# 管道符 | 把进程列表交给 grep，再筛出其中含有 python 的行。
ps aux | grep python
# 向 PID 为 12345 的进程发送终止信号，12345 是题目举例用的进程编号。
kill 12345
