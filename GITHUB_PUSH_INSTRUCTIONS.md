# GitHub 发布说明

当前会话的 GitHub 连接器具备读取权限，但创建仓库/推送文件的写权限被拒绝（403），因此未能由助手直接在线发布。本项目已在本地初始化 Git 仓库并完成一次提交（commit `aa12c0c`），可直接推送到你自己的 GitHub 账号。

## 推送步骤

1. 在 GitHub 网页新建一个公开仓库，例如 `finance-risk-scorecard-E`。
2. 在本项目目录执行：

```bash
git remote add origin https://github.com/<你的用户名>/<仓库名>.git
git branch -M main
git push -u origin main
```

3. 推送后把仓库链接与在线记分卡链接一并提交给任课教师。

## 在线记分卡

- 已发布并验证：https://risk-scorecard-wangrui.app.workbuddy.host/?sharecode=HJ66VTZKOE
- 演示账号：学号 `202364069`，密码 `20261015`
- 应用管理：WorkBuddy「设置—数据管理—应用」

## 仓库内容

包含全部源码、数据副本、S1/S2/S3 中间表、图表、PDF 报告、演示视频、AI 使用记录与登录页面源码。随机种子固定 `20261015`，一键复现命令见 `README.md`。
