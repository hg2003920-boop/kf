# 何干 - 个人介绍网站

## 项目说明

基于纯 HTML/CSS/JS 构建的单页个人介绍网站，无需任何框架依赖，打开即用。

## 技术特性

- 🎨 深色主题 + 渐变光晕背景
- ✨ Canvas 粒子动画 + 连线效果
- ⌨️ 打字机特效标题
- 📜 滚动渐显动画 (Intersection Observer)
- 🧭 导航栏高亮跟随
- 🖥️ 桌面端优化
- 📱 基础响应式适配

## 部署方式（四选一）

### 方式一：GitHub Pages（推荐，免费）

1. 在 GitHub 新建仓库，命名为 `{你的用户名}.github.io`
2. 将 `index.html` 上传到仓库根目录
3. 进入仓库 Settings → Pages → Source 选择 `main` 分支 → Save
4. 等待 1-2 分钟，访问 `https://{你的用户名}.github.io` 即可

### 方式二：Netlify Drop（最简单）

1. 打开 https://app.netlify.com/drop
2. 将 `index.html` 拖入页面
3. 自动生成域名，如 `xxx-random-name.netlify.app`

### 方式三：Vercel

1. 安装 Vercel CLI: `npm i -g vercel`
2. 在项目目录下运行: `vercel --prod`
3. 按提示完成部署

### 方式四：Cloudflare Pages

1. 将代码推送到 GitHub
2. 登录 https://dash.cloudflare.com
3. Workers & Pages → Create → Pages → Connect to Git
4. 选择仓库，部署

## 文件结构

```
个人网站/
├── index.html    # 网站主文件（包含所有 CSS/JS）
└── README.md     # 本文件
```
