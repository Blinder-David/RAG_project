以下为vscode中常用的终端语言

1.将代码保存至github
  1.cd ~/Desktop/文件夹名称
  2.git init
  3.git add .（后续三部曲）
  4.git commit -m "feat: 这次对代码做了什么修改，写到哪儿了"（后续三部曲）
  5.git remote add origin 仓库链接
  6.git branch -M main
  7.git push -u origin main（后续三部曲）

2.激活虚拟环境
  1.source .venv/bin/activate
  2.python -m pip install 库名

3.建立虚拟环境
  1.cd /Users/davidchen/Desktop/RAG_project
  2.source .venv/bin/activate
  3.which python（检验终端python是否生效）
  4.python --version
  
3.输入API密钥并配置URL
  1.echo $DASHSCOPE_API_KEY（检验终端key是否生效）
  2.export DASHSCOPE_API_KEY=你的key（配置终端key）
  3.base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"(通用地址)

4.streamlit
  1.streamlit run app.py(终端生成网页)
  2.