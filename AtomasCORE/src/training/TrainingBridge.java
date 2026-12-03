package training;

import model.BasicState;
import java.io.*;
import java.util.*;

/** Line-based interface for a single headless game. */
public class TrainingBridge {
    private BasicState state = new BasicState();
    private int turns = 0;
    private List<Integer> legal() {
        List<Integer> moves = new ArrayList<>();
        if (state.gameOver()) return moves;
        int n = state.getBoardElements().size();
        int center = state.getCentreElement();
        if (state.getNumberOfMoves() < 0) moves.add(-1);
        int limit = (center == -1 || center == -3) ? n : Math.max(1,n);
        for (int i=0; i<limit; i++) moves.add(i);
        return moves;
    }
    private String observation() {
        return "{\"board\":" + state.getBoardElements() + ",\"center\":" + state.getCentreElement()
            + ",\"score\":" + state.getScore() + ",\"turns\":" + turns
            + ",\"done\":" + (state.gameOver() || legal().isEmpty()) + ",\"legal\":" + legal() + "}";
    }
    public static void main(String[] args) throws IOException {
        TrainingBridge bridge = new TrainingBridge();
        BufferedReader input = new BufferedReader(new InputStreamReader(System.in));
        String line;
        while ((line = input.readLine()) != null) {
            line = line.trim();
            if (line.equals("quit")) break;
            if (line.startsWith("reset ")) { BasicState.setSeed(Long.parseLong(line.substring(6).trim())); bridge.state = new BasicState(); bridge.turns = 0; } else if (line.equals("reset")) { bridge.state = new BasicState(); bridge.turns = 0; }
            else if (line.startsWith("step ")) {
                try {
                    int move = Integer.parseInt(line.substring(5).trim());
                    if (!bridge.legal().contains(move)) throw new IllegalArgumentException();
                    bridge.state.move(move); bridge.turns++;
                } catch (IllegalArgumentException e) { System.out.println("{\"error\":\"illegal move\"}"); continue; }
            } else { System.out.println("{\"error\":\"unknown command\"}"); continue; }
            System.out.println(bridge.observation());
        }
    }
}

