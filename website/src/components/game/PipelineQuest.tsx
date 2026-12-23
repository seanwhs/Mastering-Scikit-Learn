import { useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Float, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { Link } from "react-router-dom";
import { ArrowRight, CheckCircle2, GraduationCap, RefreshCcw, XCircle } from "lucide-react";
import { cn } from "@/lib/utils";

/* ── Round data: every question drills a concept the books teach ───────── */

interface Choice {
  text: string;
  correct: boolean;
}

interface Round {
  stage: number; // which pipeline stage lights up
  question: string;
  why: string;
  choices: Choice[];
  bookRef: string;
  bookLink: string;
}

const ROUNDS: Round[] = [
  {
    stage: 1,
    question: "The dataset has 6.4% missing overtime values. Where must the median imputer be fitted?",
    why: "Fitting on all rows lets test-row statistics (the median) flow back into training - the classic preprocessing leak. Inside the pipeline, train-only fitting is structural, not a memory test.",
    choices: [
      { text: "On ALL rows, before the split - more data means a better median", correct: false },
      { text: "Inside the pipeline, fitted on the training fold only", correct: true },
    ],
    bookRef: "Chapter 3 - The Leak-Free Preprocessing Pipeline",
    bookLink: "/book/main-book/ch-03",
  },
  {
    stage: 1,
    question: "The split comes next. Which arrangement is honest?",
    why: "60/20/20 with stratification keeps the 19.1% attrition balance in every fold, and the test fold is a sealed envelope: it exists so the final number is truthful.",
    choices: [
      { text: "Shuffle everything into 80% train / 20% test, no stratification", correct: false },
      { text: "60/20/20 stratified; the test fold is sealed until the final report", correct: true },
    ],
    bookRef: "Chapter 3 - The split, in the correct order",
    bookLink: "/book/main-book/ch-03",
  },
  {
    stage: 2,
    question: "A brand-new department ('Space Law') arrives at the serving API. What keeps the service alive?",
    why: "handle_unknown='ignore' produces an all-zero encoding instead of a crash, and the pydantic contract still flags the unknown value as a 422 so the world outside the contract stays visible.",
    choices: [
      { text: "OneHotEncoder(handle_unknown='ignore') + a validated boundary that flags it", correct: true },
      { text: "Any encoder - scikit-learn handles unseen categories automatically", correct: false },
    ],
    bookRef: "Chapter 9 - From Notebook to Production",
    bookLink: "/book/main-book/ch-09",
  },
  {
    stage: 3,
    question: "Five candidates are cross-validated inside the training fold. When may you touch the test fold?",
    why: "The test fold answers 'how good is it really?' exactly once (test AUC 0.8045 in our run). Repeated peeking silently converts it into training data and every future score becomes optimistic.",
    choices: [
      { text: "Exactly once, for the final verdict after validation picked the winner", correct: true },
      { text: "After every model tweak, to make sure nothing got worse", correct: false },
    ],
    bookRef: "Chapter 4 - Training all five, honestly",
    bookLink: "/book/main-book/ch-04",
  },
  {
    stage: 4,
    question: "The shipping model outputs P(attrition) = 0.41 and the sidecar says decision_threshold = 0.32. What happens?",
    why: "Thresholds are business decisions, swept on validation and frozen into the metadata sidecar. 0.41 >= 0.32, so this employee is flagged for a retention call.",
    choices: [
      { text: "Flagged - 0.41 >= 0.32 triggers a retention call", correct: true },
      { text: "Not flagged - only probabilities above 0.5 count", correct: false },
    ],
    bookRef: "Chapter 4 - Choosing the threshold like an owner",
    bookLink: "/book/main-book/ch-04",
  },
  {
    stage: 5,
    question: "Month 3 in production: PSI on overtime_hours hits 2.887 - well past the 0.25 action line. What is the operator move?",
    why: "PSI crossing the action line starts a process, not a reflex: rule out a data incident or a deliberate policy change, then retrain through the same pipeline and ship a NEW versioned artifact.",
    choices: [
      { text: "Ignore it - models are stable forever once trained", correct: false },
      { text: "Investigate first; if the shift is real, retrain and ship a new versioned artifact", correct: true },
    ],
    bookRef: "Chapter 9 - Monitoring: drift is the alarm you must build",
    bookLink: "/book/main-book/ch-09",
  },
];

const STAGES = ["Raw Data", "Clean & Split", "Fit on Train", "Evaluate", "Deploy + Monitor"];

/* ── 3D scene ──────────────────────────────────────────────────────────── */

const GATE_X = [-8, -4, 0, 4, 8];
const CUBE_COUNT = 14;

function Conveyor({ completedStages }: { completedStages: number }) {
  const group = useRef<THREE.Group>(null);
  const cubeRefs = useRef<(THREE.Mesh | null)[]>([]);
  const speeds = useMemo(() => Array.from({ length: CUBE_COUNT }, (_, i) => 1.4 + (i % 5) * 0.22), []);
  const offsets = useMemo(() => Array.from({ length: CUBE_COUNT }, (_, i) => -11 + (i * 22) / CUBE_COUNT), []);

  useFrame((_, delta) => {
    cubeRefs.current.forEach((mesh, i) => {
      if (!mesh) return;
      mesh.position.x += speeds[i] * delta;
      if (mesh.position.x > 12) mesh.position.x = -12;
      // a cube that has crossed the last completed gate is "processed"
      const gateX = GATE_X[Math.min(completedStages, GATE_X.length - 1)];
      const processed = completedStages > 0 && mesh.position.x > gateX;
      const target = processed ? new THREE.Color("#0f766e") : new THREE.Color("#f59e0b");
      const mat = mesh.material as THREE.MeshStandardMaterial;
      mat.color.lerp(target, 0.08);
      mat.emissive.lerp(processed ? new THREE.Color("#134e4a") : new THREE.Color("#7c2d12"), 0.08);
    });
  });

  return (
    <group ref={group}>
      {/* platforms */}
      {GATE_X.map((x, i) => {
        const passed = i < completedStages;
        const active = i === completedStages;
        return (
          <mesh key={`platform-${i}`} position={[x, -0.5, 0]}>
            <boxGeometry args={[3.2, 1, 2.6]} />
            <meshStandardMaterial
              color={passed ? "#134e4a" : active ? "#78350f" : "#1e293b"}
              emissive={passed ? "#0f766e" : active ? "#f59e0b" : "#000000"}
              emissiveIntensity={passed ? 0.55 : active ? 0.75 : 0}
              roughness={0.5}
            />
          </mesh>
        );
      })}
      {/* gate arches */}
      {GATE_X.map((x, i) => {
        const passed = i < completedStages;
        const active = i === completedStages;
        return (
          <mesh key={`gate-${i}`} position={[x, 1.7, 0]} rotation={[0, 0, Math.PI / 2]}>
            <torusGeometry args={[1.5, 0.12, 16, 48]} />
            <meshStandardMaterial
              color={passed ? "#0f766e" : active ? "#fbbf24" : "#334155"}
              emissive={passed ? "#2dd4bf" : active ? "#fbbf24" : "#000000"}
              emissiveIntensity={passed ? 0.9 : active ? 1.2 : 0}
            />
          </mesh>
        );
      })}
      {/* floating data cubes */}
      {Array.from({ length: CUBE_COUNT }, (_, i) => (
        <Float key={`cube-${i}`} speed={1.6 + (i % 4) * 0.3} rotationIntensity={0.7} floatIntensity={0.8}>
          <mesh
            ref={(el) => {
              cubeRefs.current[i] = el;
            }}
            position={[offsets[i], 0.75, ((i % 3) - 1) * 0.6]}
            scale={0.42}
          >
            <boxGeometry args={[1, 1, 1]} />
            <meshStandardMaterial color="#f59e0b" roughness={0.3} metalness={0.15} />
          </mesh>
        </Float>
      ))}
    </group>
  );
}

/* ── HUD helpers ───────────────────────────────────────────────────────── */

function rankFor(score: number): { title: string; note: string } {
  if (score >= 600) return { title: "Principal Pipeline Engineer", note: "You could teach Chapter 3 blindfolded." };
  if (score >= 450) return { title: "Senior Engineer", note: "Leak-free and drift-aware - the books' core is yours." };
  if (score >= 250) return { title: "Solid Contributor", note: "The habits are forming. Re-read the two flagged chapters." };
  return { title: "Junior (retrain yourself)", note: "The model is fine; the pipeline discipline needs a rerun. Start with Chapter 3." };
}

/* ── Main game component ───────────────────────────────────────────────── */

export default function PipelineQuest() {
  const [roundIdx, setRoundIdx] = useState(0);
  const [answered, setAnswered] = useState<number | null>(null);
  const [score, setScore] = useState(0);
  const [streak, setStreak] = useState(0);
  const [finished, setFinished] = useState(false);
  const [wrongStages, setWrongStages] = useState<number[]>([]);

  const round = ROUNDS[roundIdx];
  const completedStages = roundIdx; // one stage advances per round

  const choose = (choiceIdx: number) => {
    if (answered !== null) return;
    setAnswered(choiceIdx);
    const correct = round.choices[choiceIdx].correct;
    if (correct) {
      const bonus = Math.min(streak, 3) * 10;
      setScore((s) => s + 100 + bonus);
      setStreak((s) => s + 1);
    } else {
      setStreak(0);
      setWrongStages((w) => [...w, round.stage]);
    }
  };

  const next = () => {
    if (roundIdx + 1 >= ROUNDS.length) {
      setFinished(true);
      return;
    }
    setRoundIdx((r) => r + 1);
    setAnswered(null);
  };

  const restart = () => {
    setRoundIdx(0);
    setAnswered(null);
    setScore(0);
    setStreak(0);
    setFinished(false);
    setWrongStages([]);
  };

  return (
    <div className="mx-auto max-w-5xl space-y-5">
      {/* stage chips */}
      <div className="flex flex-wrap items-center gap-2">
        {STAGES.map((s, i) => (
          <span
            key={s}
            className={cn(
              "rounded-full border px-3 py-1 text-xs font-medium transition-colors",
              i < completedStages
                ? "border-teal-600 bg-teal-50 text-teal-800"
                : i === completedStages && !finished
                  ? "border-amber-500 bg-amber-50 text-amber-800"
                  : "border-border bg-card text-muted"
            )}
          >
            {i + 1}. {s}
          </span>
        ))}
        <span className="ml-auto flex items-center gap-2">
          <Badge variant="teal">Score {score}</Badge>
          {streak > 1 && <Badge variant="amber">streak x{streak}</Badge>}
        </span>
      </div>

      {/* 3D canvas */}
      <div className="relative h-[380px] overflow-hidden rounded-2xl border border-border shadow-sm sm:h-[440px]">
        <Canvas dpr={[1, 2]} camera={{ position: [0, 6.8, 13.5], fov: 45 }}>
          <color attach="background" args={["#0b1220"]} />
          <ambientLight intensity={0.75} />
          <directionalLight position={[6, 10, 5]} intensity={1.25} />
          <pointLight position={[0, 3.2, 3]} intensity={30} color="#2dd4bf" distance={14} />
          <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -1.05, 0]}>
            <planeGeometry args={[60, 24]} />
            <meshStandardMaterial color="#0e1729" roughness={0.9} />
          </mesh>
          <gridHelper args={[60, 40, "#1e3a5f", "#132238"]} position={[0, -1.04, 0]} />
          <Conveyor completedStages={finished ? STAGES.length : completedStages} />
          <OrbitControls
            enablePan={false}
            minDistance={8}
            maxDistance={22}
            minPolarAngle={Math.PI / 6}
            maxPolarAngle={Math.PI / 2.1}
            target={[0, 1, 0]}
          />
        </Canvas>
        <div className="pointer-events-none absolute left-4 top-4 rounded-lg bg-slate-950/70 px-3 py-1.5 text-xs font-medium text-teal-300 backdrop-blur">
          Pipeline Quest - drag to orbit, scroll to zoom
        </div>
      </div>

      {/* question / results */}
      {!finished ? (
        <div className="rounded-2xl border border-border bg-card p-5 sm:p-6">
          <p className="text-xs font-semibold uppercase tracking-wide text-muted">
            Round {roundIdx + 1} of {ROUNDS.length}
          </p>
          <h3 className="mt-1 text-lg font-semibold">{round.question}</h3>
          <div className="mt-4 grid gap-2">
            {round.choices.map((c, i) => {
              const isAnswer = answered === i;
              const reveal = answered !== null;
              return (
                <button
                  key={i}
                  onClick={() => choose(i)}
                  disabled={reveal}
                  className={cn(
                    "flex items-start gap-3 rounded-xl border px-4 py-3 text-left text-sm font-medium transition-all",
                    !reveal && "border-border bg-background hover:border-teal-500 hover:bg-teal-50",
                    reveal && c.correct && "border-teal-600 bg-teal-50 text-teal-900",
                    reveal && isAnswer && !c.correct && "border-rose-500 bg-rose-50 text-rose-900",
                    reveal && !isAnswer && !c.correct && "border-border bg-background text-muted"
                  )}
                >
                  <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-current text-[11px]">
                    {String.fromCharCode(65 + i)}
                  </span>
                  {c.text}
                  {reveal && c.correct && <CheckCircle2 className="ml-auto h-4 w-4 text-teal-600" />}
                  {reveal && isAnswer && !c.correct && <XCircle className="ml-auto h-4 w-4 text-rose-600" />}
                </button>
              );
            })}
          </div>

          {answered !== null && (
            <div className="mt-4 rounded-xl border border-border bg-muted2/60 p-4">
              <p className="text-sm leading-relaxed text-slate-700">{round.why}</p>
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                <Link
                  to={round.bookLink}
                  className="inline-flex items-center gap-1.5 text-sm font-medium text-accent hover:underline"
                >
                  <GraduationCap className="h-4 w-4" /> {round.bookRef}
                </Link>
                <Button size="sm" onClick={next}>
                  {roundIdx + 1 >= ROUNDS.length ? "See the verdict" : "Next round"} <ArrowRight className="h-4 w-4" />
                </Button>
              </div>
            </div>
          )}
          <div className="mt-5">
            <Progress value={((roundIdx + (answered !== null ? 1 : 0)) / ROUNDS.length) * 100} />
          </div>
        </div>
      ) : (
        <div className="rounded-2xl border border-border bg-card p-6 text-center sm:p-8">
          <p className="text-4xl font-extrabold text-primary">{score} pts</p>
          <h3 className="mt-2 text-xl font-bold">{rankFor(score).title}</h3>
          <p className="mx-auto mt-1 max-w-xl text-sm text-muted">{rankFor(score).note}</p>
          {wrongStages.length > 0 && (
            <p className="mt-3 text-sm text-amber-800">
              Stages to revisit: {[...new Set(wrongStages)].map((s) => STAGES[s - 1]).join(", ")}
            </p>
          )}
          <div className="mt-5 flex flex-wrap justify-center gap-3">
            <Button onClick={restart}>
              <RefreshCcw className="h-4 w-4" /> Play again
            </Button>
            <Button variant="outline" asChild>
              <Link to="/book/main-book/ch-03">Re-read Chapter 3 (leaks)</Link>
            </Button>
            <Button variant="outline" asChild>
              <Link to="/book/main-book/ch-09">Re-read Chapter 9 (drift)</Link>
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}
