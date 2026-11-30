
from __future__ import annotations

import math
import random
import sys
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

import pygame



# 1. 3D 벡터(Vec3) & 쿼터니언(Quat) 수학 도구


# [기능 1] 3D 벡터 클래스: 3차원 위치, 속도, 방향(법선)의 사칙연산과 내적·외적·정규화 제공
@dataclass
class Vec3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def __add__(self, o: "Vec3") -> "Vec3":
        return Vec3(self.x + o.x, self.y + o.y, self.z + o.z)

    def __sub__(self, o: "Vec3") -> "Vec3":
        return Vec3(self.x - o.x, self.y - o.y, self.z - o.z)

    def __mul__(self, s: float) -> "Vec3":
        return Vec3(self.x * s, self.y * s, self.z * s)

    def __rmul__(self, s: float) -> "Vec3":
        return self.__mul__(s)

    def __neg__(self) -> "Vec3":
        return Vec3(-self.x, -self.y, -self.z)

    # 두 벡터가 얼마나 같은 방향인지 계산 (윗면 판별, 조명 밝기, 평면 충돌 거리에 사용)
    def dot(self, o: "Vec3") -> float:
        return self.x * o.x + self.y * o.y + self.z * o.z  # 두 벡터가 얼마나 같은 방향인지 계산

    def cross(self, o: "Vec3") -> "Vec3":
        return Vec3(                                       # 두 벡터 모두에 수직인 새 벡터(토크·카메라 축용)
            self.y * o.z - self.z * o.y,                   # 외적 X 성분
            self.z * o.x - self.x * o.z,                   # 외적 Y 성분
            self.x * o.y - self.y * o.x,                   # 외적 Z 성분
        )

    def length_sq(self) -> float:
        return self.x * self.x + self.y * self.y + self.z * self.z

    def length(self) -> float:
        return math.sqrt(self.length_sq())

    def normalized(self) -> "Vec3":
        mag = self.length()
        if mag < 1e-8:
            return Vec3(0.0, 0.0, 0.0)
        return Vec3(self.x / mag, self.y / mag, self.z / mag)


# [기능 2] 단위 쿼터니언 클래스: 오일러 각의 짐벌락(회전 축 겹침) 없이 3D 자세와 회전을 처리
@dataclass
class Quat:
    w: float = 1.0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    # "특정 축(axis)을 중심으로 몇 라디안(angle_rad) 회전"을 쿼터니언으로 변환
    @staticmethod
    def from_axis_angle(axis: Vec3, angle_rad: float) -> "Quat":
        n = axis.normalized()                              # 회전축의 길이를 1로 맞춤
        if n.length_sq() < 1e-12 or abs(angle_rad) < 1e-12:# 축이 없거나 회전각이 0이면
            return Quat(1.0, 0.0, 0.0, 0.0)                # 회전 없는 기본 쿼터니언 반환
        half = 0.5 * angle_rad                             # 쿼터니언은 회전각의 절반(θ/2) 사용
        s = math.sin(half)                                 # sin(θ/2) 계산
        return Quat(math.cos(half), n.x * s, n.y * s, n.z * s)  # 단위 쿼터니언 생성

    # 두 회전을 하나로 합성 (기존 자세에 새 회전을 누적할 때 사용)
    def __mul__(self, o: "Quat") -> "Quat":
        return Quat(
            self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
            self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
        )

    # 부동소수점 오차가 쌓여 크기가 변하는 것을 막기 위해 길이 1로 정규화
    def normalized(self) -> "Quat":
        mag = math.sqrt(
            self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z
        )
        if mag < 1e-8:
            return Quat(1.0, 0.0, 0.0, 0.0)
        inv = 1.0 / mag
        return Quat(self.w * inv, self.x * inv, self.y * inv, self.z * inv)

    # 3D 벡터 v를 현재 주사위의 쿼터니언 자세만큼 회전시킴
    def rotate_vec(self, v: Vec3) -> Vec3:
        u = Vec3(self.x, self.y, self.z)
        t = 2.0 * u.cross(v)
        return v + (t * self.w) + u.cross(t)


# =============================================================================
# 2. 3D 강체 주사위 물리 엔진
# =============================================================================

# [기능 3] 정육면체 주사위 기하 데이터: 8개 꼭짓점, 6개 면(마주 보는 면 합=7), 각 면의 눈(점) 위치
CUBE_CORNERS_UNIT: List[Vec3] = [
    Vec3(-1, -1, -1),  # 0
    Vec3(+1, -1, -1),  # 1
    Vec3(+1, +1, -1),  # 2
    Vec3(-1, +1, -1),  # 3
    Vec3(-1, -1, +1),  # 4
    Vec3(+1, -1, +1),  # 5
    Vec3(+1, +1, +1),  # 6
    Vec3(-1, +1, +1),  # 7
]

# (눈 숫자, 바깥 법선, 면의 가로축 u, 면의 세로축 v, 면을 이루는 4개 꼭짓점 번호)
DICE_FACES = [
    (1, Vec3(0, +1, 0),  Vec3(+1, 0, 0), Vec3(0, 0, -1), (3, 2, 6, 7)),  # 윗면
    (6, Vec3(0, -1, 0),  Vec3(+1, 0, 0), Vec3(0, 0, +1), (4, 5, 1, 0)),  # 아랫면
    (2, Vec3(0, 0, +1),  Vec3(+1, 0, 0), Vec3(0, +1, 0), (4, 7, 6, 5)),  # 앞면
    (5, Vec3(0, 0, -1),  Vec3(-1, 0, 0), Vec3(0, +1, 0), (1, 2, 3, 0)),  # 뒷면
    (3, Vec3(+1, 0, 0),  Vec3(0, 0, -1), Vec3(0, +1, 0), (5, 6, 2, 1)),  # 오른쪽면
    (4, Vec3(-1, 0, 0),  Vec3(0, 0, +1), Vec3(0, +1, 0), (0, 3, 7, 4)),  # 왼쪽면
]

PIP_PATTERNS = {
    1: [(0.0, 0.0)],
    2: [(-0.48, -0.48), (0.48, 0.48)],
    3: [(-0.50, -0.50), (0.0, 0.0), (0.50, 0.50)],
    4: [(-0.48, -0.48), (0.48, -0.48), (-0.48, 0.48), (0.48, 0.48)],
    5: [(-0.50, -0.50), (0.50, -0.50), (0.0, 0.0), (-0.50, 0.50), (0.50, 0.50)],
    6: [
        (-0.48, -0.52), (0.48, -0.52),
        (-0.48,  0.00), (0.48,  0.00),
        (-0.48,  0.52), (0.48,  0.52),
    ],
}


# [기능 4] 강체 주사위 물리 코어: 중력, 8-꼭짓점 충돌 반발, 쿨롱 마찰 회전, 정지 판정 관리
class DiceBody:
    def __init__(self, half_size: float = 0.85, mass: float = 1.0) -> None:
        self.half_size = half_size
        self.mass = mass
        side = 2.0 * half_size
        # 정육면체 관성 모멘트 공식 I = (1/6) * m * L² (모든 축이 대칭이라 숫자 하나로 계산 가능)
        self.inertia = (1.0 / 6.0) * mass * (side * side)
        self.inv_mass = 1.0 / mass
        self.inv_inertia = 1.0 / self.inertia

        # 중력, 바닥 반발/마찰 계수 및 화면 밖 이탈 방지용 4면 벽 경계
        self.gravity = -26.0
        self.restitution = 0.46
        self.friction = 0.55
        self.wall_x = 5.2
        self.wall_z_min = -4.2
        self.wall_z_max = 4.2

        # 동적 물리 상태 (위치, 선속도, 회전 자세, 각속도)
        self.pos = Vec3(0.0, 2.4, 0.0)
        self.vel = Vec3(0.0, 0.0, 0.0)
        self.quat = Quat.from_axis_angle(Vec3(1.0, 0.7, 0.3), 0.75)
        self.ang_vel = Vec3(0.5, 1.1, 0.3)

        # 상태 머신: "hover"(대기) -> "grabbed"(잡음) -> "rolling"(구르는 중) -> "settled"(정지)
        self.state = "hover"
        self.hover_time = 0.0
        self.settle_timer = 0.0
        self.rolled_value: Optional[int] = None

    # [기능 5] 구르는 중 재굴림 차단: 대기 중이거나 완전히 멈췄을 때만 새 굴림 허용
    def can_start_roll(self) -> bool:
        return self.state in ("hover", "settled")

    # 주사위를 공중 대기 상태로 리셋 (R 키)
    def reset_to_hover(self) -> None:
        self.pos = Vec3(0.0, 2.4, 0.0)
        self.vel = Vec3(0.0, 0.0, 0.0)
        self.ang_vel = Vec3(0.6, 1.2, 0.35)
        self.state = "hover"
        self.settle_timer = 0.0
        self.rolled_value = None

    # 현재 위치와 회전을 반영한 8개 꼭짓점의 월드 좌표 반환
    def world_corners(self) -> List[Vec3]:
        h = self.half_size
        return [self.pos + self.quat.rotate_vec(c * h) for c in CUBE_CORNERS_UNIT]

    # 선속도와 각속도를 부여해 주사위를 굴리기 시작 (이전 결과 숫자는 즉시 숨김)
    def launch(self, linear_vel: Vec3, angular_vel: Vec3) -> None:
        self.vel = linear_vel
        self.ang_vel = angular_vel
        self.state = "rolling"
        self.settle_timer = 0.0
        self.rolled_value = None

    # [기능 6] 스페이스바 퀵 토스: 무작위 속도와 회전으로 주사위를 위로 튕겨 던짐
    def random_toss(self) -> None:
        if not self.can_start_roll():
            return
        self.pos = Vec3(random.uniform(-0.8, 0.8), 2.3, random.uniform(-0.5, 0.5))
        vel = Vec3(
            random.uniform(-6.5, 6.5),
            random.uniform(7.5, 11.5),
            random.uniform(-6.0, 6.0),
        )
        ang = Vec3(
            random.uniform(-16.0, 16.0),
            random.uniform(-14.0, 14.0),
            random.uniform(-16.0, 16.0),
        )
        self.launch(vel, ang)

    # [기능 7] 윗면 숫자 판별: 6개 면의 법선 중 하늘(+Y)과 내적이 가장 큰 면을 찾아 1~6 반환
    def top_face_value(self) -> int:
        up = Vec3(0.0, 1.0, 0.0)
        best_val = 1
        best_dot = -2.0
        for val, normal, _, _, _ in DICE_FACES:
            world_n = self.quat.rotate_vec(normal)
            d = world_n.dot(up)
            if d > best_dot:
                best_dot = d
                best_val = val
        return best_val

    # 각속도만큼 dt 시간 동안 쿼터니언 자세 업데이트
    def _integrate_orientation(self, dt: float) -> None:
        speed = self.ang_vel.length()                      # 현재 회전 빠르기(각속도 크기)
        if speed > 1e-7:                                   # 회전 중일 때만 업데이트
            dq = Quat.from_axis_angle(self.ang_vel, speed * dt)  # dt 동안 돌아간 미소 회전 생성
            self.quat = (dq * self.quat).normalized()      # 기존 자세에 곱해 누적하고 길이 1로 정규화

    # [기능 8] 8-꼭짓점 충돌 반발 & 쿨롱 마찰 토크 솔버 
    def _resolve_plane_contacts(self, plane_normal, plane_offset, restitution, friction) -> bool:
        corners = self.world_corners()                     # 8개 꼭짓점의 현재 월드 좌표 가져오기
        penetrating = []                                   # 바닥/벽을 파고든 꼭짓점 목록
        max_pen = 0.0                                      # 가장 깊이 파고든 거리 저장용
        for p in corners:                                  # 8개 꼭짓점을 하나씩 검사
            dist = p.dot(plane_normal) - plane_offset      # 평면과의 수직 거리 (음수면 뚫고 들어감)
            if dist < 0.0:                                 # 평면 아래로 파고들었다면
                pen = -dist                                # 파고든 깊이(양수)로 변환
                penetrating.append((p, pen))               # 충돌 목록에 추가
                if pen > max_pen:                          # 최대 파고든 깊이 갱신
                    max_pen = pen
        if not penetrating:                                # 부딪힌 꼭짓점이 없으면
            return False                                   # 충돌 없음 반환

        if max_pen > 1e-4:                                 # 눈에 띄게 파고들었으면
            self.pos = self.pos + plane_normal * (max_pen * 0.92)  # 파묻힘 방지를 위해 바깥으로 92% 보정

        for _ in range(3):                                 # 여러 꼭짓점이 동시에 닿아도 안정되도록 3번 반복
            for p, _ in penetrating:                       # 파고든 각 꼭짓점마다 힘 계산
                r = p - self.pos                           # 중심에서 충돌 꼭짓점까지의 벡터(지렛대 팔)
                v_c = self.vel + self.ang_vel.cross(r)     # 꼭짓점 실제 속도 = 직진 속도 + 회전 속도(ω × r)
                v_n = v_c.dot(plane_normal)                # 평면 수직 방향으로 다가가는 속도
                if v_n >= 0.0:                             # 이미 멀어지는 중이면 건너뜀
                    continue
                e = restitution if abs(v_n) > 0.95 else 0.0# 저속(|v_n| <= 0.95)이면 반발을 0으로 꺼 미세 떨림 제거
                r_cross_n = r.cross(plane_normal)          # 회전 지렛대 효과(r × n)
                k_n = self.inv_mass + r_cross_n.length_sq() * self.inv_inertia  # 직진+회전 유효 역질량
                j_n = -(1.0 + e) * v_n / k_n               # 수직 반발 충격량 크기
                if j_n < 0.0:                              # 당기는 힘이 나오지 않게 0 이상으로 제한
                    j_n = 0.0
                impulse_n = plane_normal * j_n             # 수직 충격량 벡터 완성
                self.vel = self.vel + impulse_n * self.inv_mass               # 선속도 반발 갱신
                self.ang_vel = self.ang_vel + r.cross(impulse_n) * self.inv_inertia  # 반발 토크로 각속도 갱신

                v_c = self.vel + self.ang_vel.cross(r)     # 반발 후 꼭짓점 속도 재계산
                v_t = v_c - plane_normal * v_c.dot(plane_normal)  # 바닥을 따라 미끄러지는 접선 속도 추출
                t_speed = v_t.length()                     # 미끄러지는 빠르기
                if t_speed > 1e-5 and j_n > 0.0:           # 미끄러지고 있고 수직항력이 있으면 마찰 적용
                    t_dir = v_t * (1.0 / t_speed)          # 미끄러짐 방향 단위 벡터
                    r_cross_t = r.cross(t_dir)             # 마찰 방향 회전 지렛대(r × t)
                    k_t = self.inv_mass + r_cross_t.length_sq() * self.inv_inertia  # 접선 유효 역질량
                    j_t = -t_speed / k_t                   # 미끄러짐을 멈추는 데 필요한 마찰 충격량
                    max_f = friction * j_n                 # 쿨롱 마찰 법칙 한계(|j_t| <= μ * j_n)
                    if j_t < -max_f:                       # 최대 마찰력 한계로 제한
                        j_t = -max_f
                    impulse_t = t_dir * j_t                # 최종 마찰 충격량 벡터
                    self.vel = self.vel + impulse_t * self.inv_mass           # 마찰로 미끄러짐 감속
                    self.ang_vel = self.ang_vel + r.cross(impulse_t) * self.inv_inertia  # 마찰 토크로 주사위가 구름
        return True                                        # 충돌 처리 완료

    # [기능 9] 물리 시뮬레이션 1프레임 진행: 6회 서브스텝 분할 계산 및 0.35초 완전 정지 판정
    def step(self, dt: float, substeps: int = 6) -> None:
        dt = min(dt, 0.05)

        # 대기 상태에서는 공중에서 둥실둥실 떠다니며 천천히 회전
        if self.state == "hover":
            self.hover_time += dt
            self.pos.y = 2.4 + 0.16 * math.sin(self.hover_time * 2.6)
            self._integrate_orientation(dt)
            return

        if self.state in ("grabbed", "settled"):
            return

        # 60 FPS 한 프레임을 6등분(substeps=6)해 중력·공기 저항·4면 벽 반사 적용
        sub_dt = dt / substeps                                 # 한 프레임을 6조각으로 쪼갠 시간 간격
        for _ in range(substeps):                              # 6번 나눠 계산해 바닥 관통 방지
            self.vel.y += self.gravity * sub_dt                # 중력(g = -26.0)을 아래 방향 속도에 더함

            # 공기 저항으로 속도·회전을 서서히 감쇠
            lin_drag = max(0.0, 1.0 - 0.18 * sub_dt)           # 공기 저항(선속도 감쇠 비율)
            ang_drag = max(0.0, 1.0 - 0.35 * sub_dt)           # 공기 저항(각속도 감쇠 비율)
            self.vel = self.vel * lin_drag                     # 선속도 살짝 줄이기
            self.ang_vel = self.ang_vel * ang_drag             # 회전 속도 살짝 줄이기

            self.pos = self.pos + self.vel * sub_dt            # 위치 = 현재 위치 + 속도 * 시간
            self._integrate_orientation(sub_dt)                # 회전 자세 갱신

            # 바닥(y=0) 및 4면 투명 벽과 충돌 처리
            on_floor = self._resolve_plane_contacts(
                Vec3(0.0, 1.0, 0.0), 0.0, self.restitution, self.friction
            )
            self._resolve_plane_contacts(Vec3(1.0, 0.0, 0.0), -self.wall_x, 0.65, 0.25)      # 왼쪽 벽(x=-5.2) 반사
            self._resolve_plane_contacts(Vec3(-1.0, 0.0, 0.0), -self.wall_x, 0.65, 0.25)     # 오른쪽 벽(x=+5.2) 반사
            self._resolve_plane_contacts(Vec3(0.0, 0.0, 1.0), self.wall_z_min, 0.65, 0.25)   # 뒤쪽 벽(z=-4.2) 반사
            self._resolve_plane_contacts(Vec3(0.0, 0.0, -1.0), -self.wall_z_max, 0.65, 0.25) # 앞쪽 벽(z=+4.2) 반사

            # 바닥에 닿아 있을 때 추가 구름 저항 적용
            if on_floor:
                self.vel.x *= max(0.0, 1.0 - 1.6 * sub_dt)
                self.vel.z *= max(0.0, 1.0 - 1.6 * sub_dt)
                self.ang_vel = self.ang_vel * max(0.0, 1.0 - 2.2 * sub_dt)

        # 선속도·각속도가 기준치 미만인 상태가 0.35초 유지되면 정지 확정 및 결과 숫자 계산
        lin_speed = self.vel.length()
        ang_speed = self.ang_vel.length()
        if lin_speed < 0.08 and ang_speed < 0.15 and self.pos.y <= self.half_size + 0.14:
            self.settle_timer += dt
            if self.settle_timer >= 0.35:
                self.vel = Vec3(0.0, 0.0, 0.0)
                self.ang_vel = Vec3(0.0, 0.0, 0.0)
                self.state = "settled"
                self.rolled_value = self.top_face_value()
        else:
            self.settle_timer = 0.0



# 3. 3D 원근 카메라 & 순수 Pygame 소프트웨어 렌더러


# [기능 10] 3D 원근 카메라: 월드 3D 좌표를 카메라 기준으로 바꾸고 깊이(z)로 나누어 2D 픽셀로 투영
class Camera3D:
    def __init__(self, width: int, height: int, fov_deg: float = 48.0) -> None:
        self.width = width
        self.height = height
        self.pos = Vec3(0.0, 8.2, 11.2)
        self.target = Vec3(0.0, 0.9, 0.0)
        self.focal = (height * 0.5) / math.tan(math.radians(fov_deg * 0.5))

        # 카메라의 앞(forward), 오른쪽(right), 위(up) 직교 축 계산
        self.forward = (self.target - self.pos).normalized()
        world_up = Vec3(0.0, 1.0, 0.0)
        self.right = self.forward.cross(world_up).normalized()
        self.up = self.right.cross(self.forward).normalized()

    def world_to_camera(self, p: Vec3) -> Vec3:
        d = p - self.pos
        return Vec3(d.dot(self.right), d.dot(self.up), d.dot(self.forward))

    def project(self, p: Vec3) -> Optional[Tuple[float, float, float]]:
        c = self.world_to_camera(p)
        if c.z <= 0.15:
            return None
        sx = self.width * 0.5 + (c.x * self.focal) / c.z
        sy = self.height * 0.5 - (c.y * self.focal) / c.z
        return (sx, sy, c.z)


# 조명 밝기 계수(factor)에 맞춰 RGB 색상을 어둡거나 밝게 조절
def shade_color(base: Tuple[int, int, int], factor: float) -> Tuple[int, int, int]:
    return (
        max(0, min(255, int(base[0] * factor))),
        max(0, min(255, int(base[1] * factor))),
        max(0, min(255, int(base[2] * factor))),
    )


# [기능 11] 3D 체크무늬 테이블 렌더링: 금색 테두리와 6x5 초록 타일로 입체감 있는 바닥 표현
def draw_tabletop(surface: pygame.Surface, cam: Camera3D, dice: DiceBody) -> None:
    tiles_x = 6
    tiles_z = 5
    tile_w = (dice.wall_x * 2.0) / tiles_x
    tile_d = (dice.wall_z_max - dice.wall_z_min) / tiles_z

    pad = 0.45
    frame_pts_3d = [
        Vec3(-dice.wall_x - pad, -0.02, dice.wall_z_min - pad),
        Vec3(+dice.wall_x + pad, -0.02, dice.wall_z_min - pad),
        Vec3(+dice.wall_x + pad, -0.02, dice.wall_z_max + pad),
        Vec3(-dice.wall_x - pad, -0.02, dice.wall_z_max + pad),
    ]
    frame_2d = []
    for p in frame_pts_3d:
        pr = cam.project(p)
        if pr is not None:
            frame_2d.append((pr[0], pr[1]))
    if len(frame_2d) == 4:
        pygame.draw.polygon(surface, (42, 62, 118), frame_2d)
        pygame.draw.polygon(surface, (245, 200, 66), frame_2d, 4)

    for ix in range(tiles_x):
        for iz in range(tiles_z):
            x0 = -dice.wall_x + ix * tile_w
            x1 = x0 + tile_w
            z0 = dice.wall_z_min + iz * tile_d
            z1 = z0 + tile_d
            corners = [
                Vec3(x0, 0.0, z0),
                Vec3(x1, 0.0, z0),
                Vec3(x1, 0.0, z1),
                Vec3(x0, 0.0, z1),
            ]
            pts = []
            for p in corners:
                pr = cam.project(p)
                if pr is not None:
                    pts.append((pr[0], pr[1]))
            if len(pts) == 4:
                is_light = (ix + iz) % 2 == 0
                color = (56, 152, 118) if is_light else (46, 134, 102)
                pygame.draw.polygon(surface, color, pts)


# [기능 12] 실시간 바닥 그림자 투영: 8개 꼭짓점을 바닥에 투영 후 볼록 껍질(Convex Hull)로 외곽선 생성
def draw_dice_shadow(surface: pygame.Surface, cam: Camera3D, dice: DiceBody) -> None:
    corners = dice.world_corners()
    scale = 1.0 + max(0.0, dice.pos.y - dice.half_size) * 0.08
    projected_2d = []
    for c in corners:
        dx = (c.x - dice.pos.x) * scale
        dz = (c.z - dice.pos.z) * scale
        pr = cam.project(Vec3(dice.pos.x + dx, 0.01, dice.pos.z + dz))
        if pr is not None:
            projected_2d.append((pr[0], pr[1]))

    if len(projected_2d) < 3:
        return

    # Monotone Chain 볼록 껍질 알고리즘으로 투영점들의 바깥 테두리만 추출
    pts = sorted(set(projected_2d))
    if len(pts) < 3:
        return

    def cross_2d(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross_2d(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross_2d(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    # 주사위가 높을수록 그림자를 더 연하게 반투명 합성
    hull = lower[:-1] + upper[:-1]
    if len(hull) >= 3:
        alpha = max(35, min(135, int(135 - dice.pos.y * 16)))
        shadow_surf = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        pygame.draw.polygon(shadow_surf, (10, 22, 18, alpha), hull)
        surface.blit(shadow_surf, (0, 0))


# 주사위 면 위에 12각형 3D 폴리곤으로 원근감이 맞는 눈(점) 그리기
def draw_pip_3d(
    surface: pygame.Surface,
    cam: Camera3D,
    center: Vec3,
    u_axis: Vec3,
    v_axis: Vec3,
    radius: float,
    color: Tuple[int, int, int],
    segments: int = 12,
) -> None:
    pts = []
    for i in range(segments):
        ang = (2.0 * math.pi * i) / segments
        p = center + u_axis * (math.cos(ang) * radius) + v_axis * (math.sin(ang) * radius)
        pr = cam.project(p)
        if pr is not None:
            pts.append((pr[0], pr[1]))
    if len(pts) >= 3:
        pygame.draw.polygon(surface, color, pts)


# [기능 13] 3D 주사위 본체 렌더링: 이면 제거(Backface Culling) + 깊이 정렬(Painter's Algorithm) + 명암 조명
def draw_dice_3d(surface: pygame.Surface, cam: Camera3D, dice: DiceBody) -> Optional[pygame.Rect]:
    corners = dice.world_corners()
    light_dir = Vec3(-0.35, 0.85, 0.42).normalized()

    visible_faces = []
    all_screen_pts = []

    for val, local_n, local_u, local_v, idx_tuple in DICE_FACES:
        world_n = dice.quat.rotate_vec(local_n)
        face_center = dice.pos + world_n * dice.half_size

        # 카메라 반대쪽을 향한 뒷면은 그리지 않고 건너뜀 (Backface Culling)
        view_vec = cam.pos - face_center
        if world_n.dot(view_vec) <= 0.0:
            continue

        poly_2d = []
        depth_sum = 0.0
        for idx in idx_tuple:
            pr = cam.project(corners[idx])
            if pr is None:
                poly_2d = []
                break
            poly_2d.append((pr[0], pr[1]))
            all_screen_pts.append((pr[0], pr[1]))
            depth_sum += pr[2]

        if len(poly_2d) == 4:
            avg_depth = depth_sum * 0.25
            visible_faces.append(
                (avg_depth, val, world_n, local_u, local_v, face_center, poly_2d)
            )

    # 먼 면부터 가까운 면 순서로 그려 앞면이 뒷면을 자연스럽게 덮도록 정렬 (Painter's Algorithm)
    visible_faces.sort(key=lambda item: item[0], reverse=True)

    for _, val, world_n, local_u, local_v, face_center, poly_2d in visible_faces:
        # 광원 방향과 면 법선의 내적으로 밝기(Lambert 조명) 계산
        diff = max(0.0, world_n.dot(light_dir))
        shade = 0.58 + 0.42 * diff

        face_col = shade_color((252, 248, 236), shade)
        edge_col = shade_color((205, 168, 72), shade)

        pygame.draw.polygon(surface, face_col, poly_2d)
        pygame.draw.polygon(surface, edge_col, poly_2d, 3)

        # 각 면의 숫자에 맞는 3D 눈(점) 투영 (1번 눈은 빨간색·큰 점)
        world_u = dice.quat.rotate_vec(local_u)
        world_v = dice.quat.rotate_vec(local_v)
        pip_base = (225, 42, 52) if val == 1 else (36, 48, 86)
        pip_col = shade_color(pip_base, 0.72 + 0.28 * diff)
        pip_radius = dice.half_size * (0.24 if val == 1 else 0.16)

        for pu, pv in PIP_PATTERNS[val]:
            pip_center = (
                face_center
                + world_n * 0.008
                + world_u * (pu * dice.half_size)
                + world_v * (pv * dice.half_size)
            )
            draw_pip_3d(surface, cam, pip_center, world_u, world_v, pip_radius, pip_col)

    if not all_screen_pts:
        return None
    xs = [p[0] for p in all_screen_pts]
    ys = [p[1] for p in all_screen_pts]
    return pygame.Rect(int(min(xs)), int(min(ys)), int(max(xs) - min(xs)), int(max(ys) - min(ys)))



# 4. 메인 게임 루프 & 마우스 플릭 인터랙션


# [기능 14] 메인 루프: 키보드·마우스 플릭 입력 처리, 물리 스텝 실행, 화면 및 결과 HUD 렌더링
def main() -> None:
    pygame.init()
    width, height = 960, 640
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("3D Dice Roller")
    clock = pygame.time.Clock()

    font_big = pygame.font.SysFont("Segoe UI", 56, bold=True)
    font_small = pygame.font.SysFont("Segoe UI", 16)

    cam = Camera3D(width, height)
    dice = DiceBody()

    # 마우스 드래그 및 최근 8프레임 플릭 속도 추적용 변수
    dragging = False
    drag_samples: deque[Tuple[float, int, int]] = deque(maxlen=8)
    last_mouse = (0, 0)
    dice_rect: Optional[pygame.Rect] = None

    running = True
    while running:
        dt = clock.tick(60) / 1000.0
        now = pygame.time.get_ticks() / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            # 키보드 입력: ESC 종료, Space 퀵 토스(구르는 중 차단), R 리셋
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE and dice.can_start_roll():
                    dice.random_toss()
                elif event.key == pygame.K_r:
                    dragging = False
                    dice.reset_to_hover()

            # 마우스 좌클릭: 주사위가 완전히 멈춘 상태일 때만 공중으로 들어 올리고 이전 결과 숫자 숨김
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if dice.can_start_roll():
                    mx, my = event.pos
                    can_grab = True
                    if dice_rect is not None:
                        expanded = dice_rect.inflate(140, 140)
                        can_grab = expanded.collidepoint(mx, my) or dice.state in ("hover", "settled")
                    if can_grab:
                        dragging = True
                        dice.state = "grabbed"
                        dice.vel = Vec3(0.0, 0.0, 0.0)
                        dice.ang_vel = Vec3(0.0, 0.0, 0.0)
                        dice.rolled_value = None
                        dice.pos = Vec3(
                            max(-2.5, min(2.5, (mx - width * 0.5) / 110.0)),
                            2.5,
                            max(-2.0, min(2.0, (my - height * 0.5) / 110.0)),
                        )
                        last_mouse = (mx, my)
                        drag_samples.clear()
                        drag_samples.append((now, mx, my))

            # 마우스 드래그: 커서를 부드럽게 따라가며 3D 트랙볼처럼 주사위 회전
            elif event.type == pygame.MOUSEMOTION and dragging:    # 잡은 채로 마우스를 움직일 때
                mx, my = event.pos                                 # 현재 마우스 위치
                dx, dy = mx - last_mouse[0], my - last_mouse[1]    # 직전 대비 이동량(dx, dy)
                last_mouse = (mx, my)                              # 마지막 위치 갱신
                drag_samples.append((now, mx, my))                 # 최근 8프레임(deque maxlen=8)에 기록

                target_x = max(-3.5, min(3.5, (mx - width * 0.5) / 95.0))
                target_z = max(-2.6, min(2.6, (my - height * 0.52) / 95.0))
                dice.pos.x += (target_x - dice.pos.x) * 0.35
                dice.pos.z += (target_z - dice.pos.z) * 0.35
                dice.pos.y = 2.5

                if abs(dx) + abs(dy) > 0:                          # 커서가 움직였다면
                    rot_y = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), dx * 0.015)  # 가로 이동 -> Y축 회전
                    rot_x = Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), dy * 0.015)  # 세로 이동 -> X축 회전
                    dice.quat = (rot_y * rot_x * dice.quat).normalized()           # 트랙볼처럼 공중 회전

            # 마우스 뗌: 최근 8프레임 커서 속도를 3D 발사 속도 + 회전 각속도로 변환
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1 and dragging:  # 마우스를 떼어 던질 때
                dragging = False                                   # 드래그 종료
                vx_px, vy_px = 0.0, 0.0
                if len(drag_samples) >= 2:
                    t0, x0, y0 = drag_samples[0]                       # 최대 8프레임 전 커서 기록
                    t1, x1, y1 = drag_samples[-1]                      # 방금 뗀 순간의 커서 기록
                    span = max(0.016, t1 - t0)                         # 경과 시간 (0으로 나누기 방지)
                    vx_px = (x1 - x0) / span
                    vy_px = (y1 - y0) / span                           # 초당 마우스 플릭 속도(px/s)

                flick_speed = math.hypot(vx_px, vy_px)             # 전체 플릭 빠르기
                vx = max(-14.0, min(14.0, vx_px * 0.011))          # 2D 가로 속도 -> 3D X 발사 속도
                vz = max(-14.0, min(14.0, vy_px * 0.011))          # 2D 세로 속도 -> 3D Z 발사 속도
                vy = min(13.5, 4.8 + flick_speed * 0.0045)         # 세게 튕길수록 공중으로 더 높이 뜸
                ang_vel = Vec3(                                    # 플릭 방향에 맞춘 구름 각속도 + 약간의 랜덤
                    max(-22.0, min(22.0, vy_px * 0.022 + random.uniform(-3.0, 3.0))),
                    random.uniform(-6.0, 6.0),
                    max(-22.0, min(22.0, -vx_px * 0.022 + random.uniform(-3.0, 3.0))),
                )
                dice.launch(Vec3(vx, vy, vz), ang_vel)             # rolling 상태로 전환하며 발사

        # 물리 엔진 업데이트
        dice.step(dt)

        # 배경 -> 테이블 -> 그림자 -> 3D 주사위 -> 플릭 궤적 순서로 화면 그리기
        screen.fill((24, 34, 62))
        pygame.draw.rect(screen, (30, 44, 80), (0, 0, width, height // 2))

        draw_tabletop(screen, cam, dice)
        draw_dice_shadow(screen, cam, dice)
        dice_rect = draw_dice_3d(screen, cam, dice)

        if dragging and len(drag_samples) >= 2:
            trail_pts = [(x, y) for _, x, y in drag_samples]
            pygame.draw.lines(screen, (255, 224, 96), False, trail_pts, 4)

        # HUD: 완전히 멈췄을 때만 상단 중앙에 결과 숫자 표시 (새 굴림 시작 시 즉시 사라짐)
        if dice.state == "settled" and dice.rolled_value is not None:
            number_surf = font_big.render(str(dice.rolled_value), True, (255, 224, 96))
            screen.blit(number_surf, (width // 2 - number_surf.get_width() // 2, 18))

        controls = font_small.render(
            "Left-Click & Flick: Roll   |   Space: Quick Toss   |   R: Reset   |   Esc: Quit",
            True,
            (168, 184, 214),
        )
        screen.blit(controls, (width // 2 - controls.get_width() // 2, height - 30))

        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()