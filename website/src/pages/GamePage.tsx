import { Link } from "react-router-dom";
import { Gamepad2 } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import PipelineQuest from "@/components/game/PipelineQuest";

export default function GamePage() {
  return (
    <div className="space-y-6">
      <header className="rounded-xl border border-border bg-card p-6">
        <Badge variant="teal" className="mb-3">
          <Gamepad2 className="h-3.5 w-3.5" /> React Three Fiber
        </Badge>
        <h1 className="text-2xl font-bold">Pipeline Quest - the 3D leak-hunting game</h1>
        <p className="mt-2 max-w-3xl text-sm text-muted">
          Data cubes flow down the six-layer pipeline. Each round asks a real
          operations question - the same ones the books drill. Answer
          correctly and the gate turns teal and the cubes beyond it are
          processed; answer wrong and the stage stays flagged for review.
          Six rounds, streak bonuses, one verdict.
        </p>
        <p className="mt-2 text-xs text-muted">
          New here?{" "}
          <Link className="text-accent underline" to="/book/main-book/ch-03">
            Chapter 3
          </Link>{" "}
          is the cheat sheet the game tests.
        </p>
      </header>

      <PipelineQuest />
    </div>
  );
}
