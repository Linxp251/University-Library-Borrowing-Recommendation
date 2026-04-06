# 智阅AI Docker 部署完整教程（新手版）

> 本教程从零开始，手把手教你用 Docker 将「智阅AI」项目部署到阿里云服务器。
> 所有配置文件已经写好，你只需要按步骤操作即可。

---

## 目录

1. [Docker 是什么？](#1-docker-是什么)
2. [你的项目结构](#2-你的项目结构)
3. [第一步：安装 Docker Desktop（本地）](#3-第一步安装-docker-desktop)
4. [第二步：配置环境变量](#4-第二步配置环境变量)
5. [第三步：本地构建和测试](#5-第三步本地构建和测试)
6. [第四步：购买阿里云服务器](#6-第四步购买阿里云服务器)
7. [第五步：服务器安装 Docker](#7-第五步服务器安装-docker)
8. [第六步：上传项目到服务器](#8-第六步上传项目到服务器)
9. [第七步：服务器上启动](#9-第七步服务器上启动)
10. [第八步：配置域名和 HTTPS](#10-第八步配置域名和-https)
11. [常用命令速查](#11-常用命令速查)
12. [常见问题](#12-常见问题)

---

## 1. Docker 是什么？

Docker 把你的代码 + 所有环境（Python、MySQL、Node.js……）打包成一个"集装箱"，放到任何电脑上都能直接运行。

| 概念 | 类比 | 说明 |
|---|---|---|
| **镜像 (Image)** | 安装光盘 | 包含代码+环境的打包文件 |
| **容器 (Container)** | 运行中的虚拟机 | 从镜像启动的运行实例 |
| **Dockerfile** | 安装说明书 | 告诉 Docker 怎么打包（已写好） |
| **docker-compose.yml** | 一键启动脚本 | 同时启动所有服务（已写好） |

---

## 2. 你的项目结构

以下文件已经全部准备好，不需要你修改：

```
d:\rc\
├── Dockerfile.backend       ← 后端打包说明（已写好）
├── Dockerfile.frontend      ← 前端打包说明（已写好）
├── docker-compose.yml       ← 一键启动配置（已写好）
├── .dockerignore            ← 打包排除规则（已写好）
├── .env                     ← 环境变量（第4步需要你改一下）
├── deploy/
│   └── nginx.conf           ← Nginx 配置（已写好）
├── rc-backend-api/          ← 后端代码
├── rc-admin-web/            ← 前端代码
├── rc s/                    ← 推荐引擎
└── database/                ← 数据库初始化 SQL
```

Docker 会自动启动 4 个服务：

| 服务 | 说明 | 端口 |
|---|---|---|
| zhiyue-frontend | 前端网页（Nginx） | 80 |
| zhiyue-backend | 后端 API（FastAPI） | 8000 |
| zhiyue-mysql | MySQL 数据库 | 3306 |
| zhiyue-neo4j | Neo4j 图数据库 | 7687 |

---

## 3. 第一步：安装 Docker Desktop

### 3.1 下载

浏览器打开 https://www.docker.com/products/docker-desktop/，点 **Download for Windows**。

### 3.2 安装

1. 双击 `Docker Desktop Installer.exe`
2. 勾选 **Use WSL 2 instead of Hyper-V**
3. 点 OK，等待安装
4. **重启电脑**

### 3.3 验证

重启后 Docker Desktop 自动启动（右下角有鲸鱼图标）。打开 PowerShell 验证：

```powershell
docker --version
docker compose version
```

两条命令都有输出就说明装好了。

---

## 4. 第二步：配置环境变量

打开 `d:\rc\.env` 文件，修改以下内容：

```env
# 数据库密码（自定义，所有服务会统一用这个）
DB_PASSWORD=zhiyue123456

# Neo4j 密码
NEO4J_PASSWORD=zhiyue123456

# 千问 API Key（填你自己的，从阿里云 DashScope 控制台获取）
DASHSCOPE_API_KEY=sk-你的真实key

# JWT 密钥（随便填一串长字符，生产环境不要用默认值）
JWT_SECRET_KEY=myproject-secret-key-2024-zhiyue
```

**只需要改这 4 个值**，其他所有配置都已经在 docker-compose.yml 里写好了。

---

## 5. 第三步：本地构建和测试

### 5.1 构建镜像

打开 PowerShell：

```powershell
cd d:\rc

# 构建（首次约 10-20 分钟，之后有缓存会很快）
docker compose build
```

你会看到它自动执行：
- 下载 Python 基础镜像 → 安装 PyTorch → 安装所有 Python 包
- 下载 Node.js 镜像 → 安装 npm 包 → 构建前端
- 下载 MySQL、Neo4j、Nginx 镜像

### 5.2 启动

```powershell
# 启动所有服务（-d = 后台运行）
docker compose up -d
```

### 5.3 检查状态

```powershell
docker compose ps
```

看到 4 个服务都是 `running` 就成功了：

```
NAME               STATUS
zhiyue-mysql       running (healthy)
zhiyue-neo4j       running
zhiyue-backend     running
zhiyue-frontend    running
```

### 5.4 验证

打开浏览器访问 **http://localhost**，能看到智阅AI首页就说明成功。

### 5.5 如果出问题

```powershell
# 看后端日志（排查报错）
docker compose logs backend -f
# 按 Ctrl+C 退出

# 看所有服务日志
docker compose logs -f

# 重启某个服务
docker compose restart backend

# 全部停止
docker compose down
```

---

## 6. 第四步：购买阿里云服务器

### 6.1 购买

打开 https://ecs.console.aliyun.com/，点「创建实例」：

| 选项 | 选什么 |
|---|---|
| 地域 | 离你最近的（如华东1杭州） |
| 规格 | **最低 4核8GB**（如 ecs.c7.xlarge，约 200 元/月）<br>省钱可选 2核4GB（约 80 元/月，需关掉 Neo4j） |
| 镜像 | **Ubuntu 22.04** |
| 硬盘 | **60-100GB SSD** |
| 带宽 | **5Mbps** |

### 6.2 安全组

创建完实例后，在安全组里开放端口：

| 端口 | 用途 |
|---|---|
| 22 | SSH 登录 |
| 80 | 网站访问 |
| 443 | HTTPS |

### 6.3 记下公网 IP

创建完成后记下服务器的**公网 IP 地址**，后面要用。

---

## 7. 第五步：服务器安装 Docker

用 SSH 登录服务器：

```bash
ssh root@你的服务器IP
```

然后执行：

```bash
# 安装 Docker（一行命令）
curl -fsSL https://get.docker.com | sh

# 启动并设置开机自启
systemctl start docker
systemctl enable docker

# 验证
docker --version
docker compose version
```

---

## 8. 第六步：上传项目到服务器

回到你的 Windows 电脑，打开 PowerShell。

### 8.1 导出数据库（本地执行）

```powershell
cd d:\rc\deploy
.\export_db.bat
```

输入 MySQL 密码，生成 `library_recommend_dump.sql` 文件。

### 8.2 打包上传（本地执行）

```powershell
cd d:\rc

# 打包（排除不需要的大文件）
tar --exclude="node_modules" --exclude=".git" --exclude="__pycache__" --exclude="venv" -czf project.tar.gz rc-backend-api rc-admin-web "rc s" deploy database docker-compose.yml Dockerfile.backend Dockerfile.frontend .env .dockerignore

# 上传到服务器（替换为你的服务器 IP）
scp project.tar.gz root@你的服务器IP:/opt/
```

### 8.3 解压（在服务器上执行）

```bash
ssh root@你的服务器IP

mkdir -p /opt/zhiyue-ai
cd /opt
tar xzf project.tar.gz -C zhiyue-ai/
cd /opt/zhiyue-ai
ls
# 应该看到: rc-backend-api  rc-admin-web  rc s  deploy  database  docker-compose.yml  Dockerfile.backend  Dockerfile.frontend  .env
```

### 8.4 上传数据库文件

```powershell
# 在本地执行
scp d:\rc\deploy\library_recommend_dump.sql root@你的服务器IP:/opt/zhiyue-ai/database/
```

---

## 9. 第七步：服务器上启动

SSH 在服务器上操作：

```bash
cd /opt/zhiyue-ai

# 确认 .env 文件内容正确
cat .env

# 构建并启动（首次约 15-25 分钟）
docker compose up -d --build

# 查看状态
docker compose ps

# 看后端日志确认没报错
docker compose logs backend -f
# 看到 "Application startup complete" 就成功了
# 按 Ctrl+C 退出
```

如果数据库是空的（没有图书数据），导入：

```bash
# 等 MySQL 完全启动后（约 30 秒）
docker compose exec -T mysql mysql -u root -p'zhiyue123456' library_recommend < database/library_recommend_dump.sql
```

### 验证

浏览器打开 `http://你的服务器公网IP`，能看到网站就成功了。

---

## 10. 第八步：配置域名和 HTTPS

### 10.1 域名解析

在你的域名管理面板添加：

| 类型 | 主机记录 | 记录值 |
|---|---|---|
| A | @ | 你的服务器公网 IP |
| A | www | 你的服务器公网 IP |

等 5-10 分钟 DNS 生效。

### 10.2 免费 SSL 证书

```bash
# 安装 certbot
apt install -y certbot

# 暂停前端（释放 80 端口给 certbot）
docker compose stop frontend

# 申请证书（替换为你的域名）
certbot certonly --standalone -d yourdomain.com

# 重启前端
docker compose start frontend
```

证书路径：`/etc/letsencrypt/live/yourdomain.com/`

之后在 `deploy/nginx.conf` 中添加 HTTPS 配置（listen 443 + ssl_certificate），然后 `docker compose up -d --build frontend` 即可。

---

## 11. 常用命令速查

| 场景 | 命令 |
|---|---|
| 查看所有服务状态 | `docker compose ps` |
| 查看后端日志 | `docker compose logs backend -f` |
| 重启后端 | `docker compose restart backend` |
| 重启所有 | `docker compose restart` |
| 停止所有（保留数据） | `docker compose down` |
| 停止并清除数据 | `docker compose down -v`（危险！） |
| 进入后端容器 | `docker compose exec backend bash` |
| 进入 MySQL | `docker compose exec mysql mysql -u root -p` |
| 备份数据库 | `docker compose exec mysql mysqldump -u root -p library_recommend > backup.sql` |
| 更新代码后重部署 | `docker compose up -d --build` |
| 查看资源占用 | `docker stats` |
| 清理无用镜像 | `docker system prune -a` |

---

## 12. 常见问题

**Q: 构建太慢？**
已配置清华 pip 镜像源。如果 npm 也慢，在 Dockerfile.frontend 的 `npm install` 前加一行：
`RUN npm config set registry https://registry.npmmirror.com`

**Q: 后端报 "Can't connect to MySQL"？**
MySQL 启动需要时间，docker-compose.yml 已配置健康检查等待，但偶尔仍需手动重启：
`docker compose restart backend`

**Q: 服务器 2核4GB 够用吗？**
勉强可以，但建议在 docker-compose.yml 中注释掉 neo4j 服务（知识图谱功能会降级为内存模式，其他功能正常）。

**Q: 换服务器麻烦吗？**
不麻烦。新服务器装 Docker → 上传代码 → `docker compose up -d`，20 分钟搞定。

**Q: 怎么备份？**
```bash
# 备份数据库
docker compose exec mysql mysqldump -u root -p'zhiyue123456' library_recommend > backup_$(date +%Y%m%d).sql
# 备份整个项目
tar czf /tmp/zhiyue-backup.tar.gz /opt/zhiyue-ai/
```
