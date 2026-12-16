# TorchTCAD | CUDA benchmark kit

이 묶음은 1D MOS 커패시터 준정적 전하·용량 솔버와 별도의 3D 잔차 연산 실험이다. 산화막과 Si 경계의 정전기 응답을 푼다. 3D 트랜지스터 I–V 예측이나 공정 보증에는 사용할 수 없다. 상세 조건은 TorchTCAD_CUDA_ko.md를 참고한다.

## 1. 기록과 예제 확인

압축을 풀고 해당 폴더에서 실행한다. verify.py는 Python 표준 라이브러리만 쓴다. 재학습하거나 시간을 다시 재면 파일 내용이 달라지므로 먼저 기록 검사를 하고, 실험은 폴더 복사본에서 수행한다.

```
python verify.py
python demo.py --backend cuda --mode learned32 --out local.csv
python demo.py --backend cpu --mode base128 --out reference128.csv
python demo.py --backend cuda --mode learned24 --p0 1e17 --eot 1.5 --enrichment 0.5 --decay 1.2 --out edited.csv
```

데모 CSV는 각각 유효 게이트 전압(V), 표면 전위(V), 게이트 전하 밀도(C/m²), 준정적 정전용량 밀도(F/m²), Q/Cox(V), C/Cox, 반복 횟수다. 출력 전압은 고정된 33점이다. p0 단위는 cm⁻³, eot는 nm, decay는 Debye 길이의 배수다. demo3060.csv와 democpu.csv는 기본 소자에서 학습 32구간을 사용한 기록이다.

## 2. 의존성과 실행 환경

- CPU 재현은 Python, NumPy, SciPy, Numba를 쓴다. 로컬 학습·참조 환경은 Python 3.10.2, NumPy 2.2.6, SciPy 1.15.3, Numba 0.61.2였다.
- CUDA 데모에는 NumPy, NVIDIA 드라이버와 CUDA Toolkit의 NVRTC가 필요하다. cuda_driver.py가 NVRTC 및 Driver API를 호출한다. CUDA_PATH 또는 NVRTC_LIBRARY 환경변수로 Toolkit 또는 NVRTC DLL 파일을 지정할 수 있다. 단일 GPU 0번에서 실행한다. Windows RTX 3060과 5880에서 확인했고 Linux 경로는 미검증이다.
- 전체 성능 측정 호스트는 Python 3.14.2, NumPy 2.4.0, SciPy 1.17.1, Numba 0.68.1, llvmlite 0.50.0, NVRTC 12.9였다. DEVSIM 대조는 devsim 2.13.0, 3D 비교는 PyTorch 2.10.0+cu128을 추가한다. 그림은 Matplotlib 3.10.8로 생성했다. 서로 다른 Python 버전에는 호환되는 패키지 버전을 선택한다.
- 실행 중인 장치가 없는 환경에서 벤치마크한다. 여러 메모리 버퍼를 할당하므로 대규모 배치가 작동하는지 먼저 확인한다. 결과물에 접속 설정 및 장비 인증 정보는 없다.

## 3. 실험 순서

아래 명령은 원본 기록을 덮어쓸 수 있으므로 복사본에서 수행한다. 학습은 이미 끝난 가중치로 대체할 수 있다.

```
python fit_dual.py
python fit_dual24.py
python check_dual.py
python accuracy_dual.py
python fields_dual.py
python measure_dual.py
python devsim_bench.py 32 64 5 dev32.json
python devsim_bench.py 128 64 5 dev128.json
python residual3d.py
python plot.py
```

- model.py에 물성, 비균일 메시, 기존 유한체적 이산화, CPU 해석기가 있다. gpu_dual.py는 CUDA C++ 커널을 문자열로 포함한다. 실제 사용 가중치는 dual150.npz와 dual24_150.npz다. 150은 내부 전위 손실 계수 0.15의 표기다.
- training_dual.json과 training_dual24.json은 학습 기록이다. 32구간 파일에는 손실 가중치 세 개의 검증 기록이 있다. dual_gradient.json은 학습 계수와 전하 가중치에 대한 내부장 손실 기울기의 중앙차분 검사다.
- performance_dual.json에는 배치 크기별 CPU·GPU 시간 원자료와 CPU 기준 구현 대비 최대 차이가 있다. 64, 512, 32768은 소자 수다. base128은 128구간 CUDA, nn32는 32구간 학습 CUDA, extrap20은 20·40구간 Richardson 외삽이다. CPU 열은 전용 다중 스레드 기준이다.
- accuracy_dual.json에는 시간 측정과 동일한 소자(timing), 모델 선정 후의 새 세트(blind), 범위를 일부 벗어난 세트(ood)가 있다. fields_dual.json은 독립적인 SciPy 재계산이다. dev32.json과 dev128.json에서 DEVSIM 시간 단위는 초이며, 나머지 벤치마크의 median_ms는 밀리초다. devsim_bench.py 실행 시 표준 출력이 많으므로 파일로 리디렉션할 수 있다.
- residual3d.py와 residual3d.json은 장치 메모리에 이미 상주하는 3차원 상태에서 세 방정식 잔차만 비교한다. 1D 솔버의 성능과 별개다.
- history 폴더에 결합 계수만 학습한 초기 접근의 기록을 담았다. 초기 방식의 실패와 비교하기 위한 보조 자료다. 해당 폴더의 파이썬 파일을 실행하려면 model.py를 그 폴더에 복사한다. 난수 시드와 최적화 횟수는 스크립트에 있다. CPU·라이브러리 변경으로 재학습 가중치가 달라질 수 있다.
