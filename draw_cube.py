"""绘制 encoder 张量形状的带网格立方体（长方体）。

四维语义（输入顺序：长 面 高 宽）：
    长  -> 句子数量      (立方体在 x 方向的长度)
    面  -> 注意力头数量  (用立方体的个数表示)
    高  -> 一句话的字数  (立方体在 z 方向的高度)
    宽  -> 字向量维度    (立方体在 y 方向的宽度)

用法：
    python draw_cube.py              # 默认 4 4 24 32
    python draw_cube.py 4 4 24 32    # 长 面 高 宽 -> 4 个立方体
    python.exe draw_cube.py 4 24 32    # 只给 3 个 -> 单个立方体（旧方案）

特点：
- 每个维度按 1 为单位划分网格。
- 只绘制当前视角下能看到的 3 个面，背面（看不到的面）自动隐藏。
- “面” 有几个就并排画几个立方体。
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

# 让中文正常显示（Windows 自带字体）
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False


def view_direction(elev_deg, azim_deg):
    """返回从原点指向相机的单位方向向量。"""
    elev = np.radians(elev_deg)
    azim = np.radians(azim_deg)
    return np.array([
        np.cos(elev) * np.cos(azim),
        np.cos(elev) * np.sin(azim),
        np.sin(elev),
    ])


def face_grid(axis, level, u_count, v_count, origin):
    """生成某个面上的网格线段。

    axis: 'x' / 'y' / 'z'，表示该面垂直于哪个轴。
    level: 该轴上的常量值（局部坐标，0 或对应的维度大小）。
    u_count, v_count: 面内两个方向的网格数量。
    origin: (ox, oy, oz) 整个立方体在世界坐标里的平移量。
    返回 (面四个角点, 网格线段列表)，坐标均已加上 origin。
    """
    ox, oy, oz = origin

    def p(x, y, z):
        return (x + ox, y + oy, z + oz)

    lines = []
    if axis == 'x':
        # 面在 x=level，平面内为 (y, z)
        for y in range(u_count + 1):
            lines.append([p(level, y, 0), p(level, y, v_count)])
        for z in range(v_count + 1):
            lines.append([p(level, 0, z), p(level, u_count, z)])
        corners = [p(level, 0, 0), p(level, u_count, 0),
                   p(level, u_count, v_count), p(level, 0, v_count)]
    elif axis == 'y':
        # 面在 y=level，平面内为 (x, z)
        for x in range(u_count + 1):
            lines.append([p(x, level, 0), p(x, level, v_count)])
        for z in range(v_count + 1):
            lines.append([p(0, level, z), p(u_count, level, z)])
        corners = [p(0, level, 0), p(u_count, level, 0),
                   p(u_count, level, v_count), p(0, level, v_count)]
    else:  # axis == 'z'
        # 面在 z=level，平面内为 (x, y)
        for x in range(u_count + 1):
            lines.append([p(x, 0, level), p(x, v_count, level)])
        for y in range(v_count + 1):
            lines.append([p(0, y, level), p(u_count, y, level)])
        corners = [p(0, 0, level), p(u_count, 0, level),
                   p(u_count, v_count, level), p(0, v_count, level)]
    return corners, lines


def add_cube(ax, nx, ny, nz, origin, vd, facecolor, edgecolor):
    """在 origin 处画一个 nx*ny*nz 的立方体，只画朝向相机的面。"""
    faces = [
        ('x', nx, np.array([1, 0, 0]), ny, nz),
        ('x', 0,  np.array([-1, 0, 0]), ny, nz),
        ('y', ny, np.array([0, 1, 0]), nx, nz),
        ('y', 0,  np.array([0, -1, 0]), nx, nz),
        ('z', nz, np.array([0, 0, 1]), nx, ny),
        ('z', 0,  np.array([0, 0, -1]), nx, ny),
    ]
    for axis, level, normal, u_count, v_count in faces:
        # 法线与视线方向同向 -> 该面朝向相机，可见
        if np.dot(normal, vd) <= 1e-9:
            continue
        corners, lines = face_grid(axis, level, u_count, v_count, origin)
        ax.add_collection3d(Poly3DCollection(
            [corners], facecolor=facecolor, edgecolor='none', alpha=0.9))
        ax.add_collection3d(Line3DCollection(
            lines, colors=edgecolor, linewidths=0.6))


def draw_cube(shape=(4, 4, 24, 32), elev=25, azim=-50,
              facecolor='#bcd4e6', edgecolor='#2b5d77'):
    # 长 面 高 宽
    length, faces_n, height, width = shape
    nx, ny, nz = length, width, height  # 单个立方体的 x/y/z 尺寸

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection='3d')
    vd = view_direction(elev, azim)

    gap = max(1, nx // 2)          # 立方体之间的间隔
    step = nx + gap                # 相邻立方体在 x 方向的中心间距

    # 从远到近绘制，保证近处立方体压在远处之上
    order = sorted(range(faces_n), key=lambda i: i * step * vd[0])
    for i in order:
        origin = (i * step, 0, 0)
        add_cube(ax, nx, ny, nz, origin, vd, facecolor, edgecolor)

    total_x = step * (faces_n - 1) + nx
    ax.set_xlim(0, total_x)
    ax.set_ylim(0, ny)
    ax.set_zlim(0, nz)
    ax.set_box_aspect((total_x, ny, nz))
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel(f'长 = {length} (面={faces_n})')
    ax.set_ylabel(f'宽 = {width}')
    ax.set_zlabel(f'高 = {height}')
    ax.set_title(f'长{length} 面{faces_n} 高{height} 宽{width}  ->  {faces_n} 个 {nx}x{ny}x{nz} 立方体')
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    if len(sys.argv) == 5:
        # 长 面 高 宽
        shape = tuple(int(v) for v in sys.argv[1:5])
    elif len(sys.argv) == 4:
        # 长 高 宽 -> 不带“面”，即单个立方体（面=1，旧立方体方案）
        length, height, width = (int(v) for v in sys.argv[1:4])
        shape = (length, 1, height, width)
    else:
        shape = (4, 4, 24, 32)
    draw_cube(shape)
