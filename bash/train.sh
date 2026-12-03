# 进入vision_yolo文件夹
cd ~/vision_yolo
# 显示我当前所在目录的绝对路径
pwd
# 列出这个路径下的所有文件
ls -lah dataset/images/train
# 在指定文件夹中找到jpg格式的文件，显示找到了多少张
find dataset/images -name "*.jpg" | wc -l

# 在当前位置创建两个目录logs和backup 如果缺少上级目录runs就一起创建
mkdir -p runs/logs backup
# 把dataset/data.yaml复制到backup下的data_backup.yam
cp dataset/data.yaml backup/data_backup.yaml
# 把data_backup.yam已到runs/logs
mv backup/data_backup.yaml runs/logs/
# 删掉这个目录下的data_backup.yam
rm runs/logs/data_backup.yaml

# 给 scripts/train.sh 增加执行权限，使它可以作为程序直接运行
chmod +x scripts/train.sh
# 运行当前目录下的训练脚本，把正常输出和错误信息一起写入训练日志
./scripts/train.sh > runs/logs/train.log 2>&1
# 看文件末尾最后二十行
tail -n 20 runs/logs/train.log
# 跟踪显示文件末尾的增加行
tail -f runs/logs/train.log
# 显示含小写error的行和行号
grep -n "error" runs/logs/train.log
# 输出train finished并追加进train.log
echo "train finished" >> runs/logs/train.log

# 列出系统进程，再筛出其中含有 python 的行
ps aux | grep python
# 像pid为12345的进程发送终止信号
kill 12345
