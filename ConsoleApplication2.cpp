#include <iostream>
#include <vector>
#include <omp.h>
#include <fstream>
#include <iomanip>
#include <cmath> 

using namespace std;

// Глобальний замок (Реалізація Лаб №3 - Синхронізація)
omp_lock_t cout_lock;

void printMatrixToFile(ofstream& file, const vector<vector<double>>& matrix, int N, string name) {
    file << "\nMatricya " << name << " (" << N << "x" << N << "):\n";
    if (N > 15) {
        file << "[Matricya zanadto velyka dlya zruchnogo pereglyadu]\n";
        return;
    }
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            file << setw(8) << fixed << setprecision(2) << matrix[i][j] << " ";
        }
        file << "\n";
    }
}

void generateMatrixAuto(vector<vector<double>>& matrix, int N) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            matrix[i][j] = (rand() % 100) / 10.0;
}

bool readFromFile(vector<vector<double>>& A, vector<vector<double>>& B, int N, string filename) {
    ifstream file(filename);
    if (!file.is_open()) return false;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) file >> A[i][j];
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) file >> B[i][j];
    file.close();
    return true;
}

void fillByFunction(vector<vector<double>>& A, vector<vector<double>>& B, int N) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            A[i][j] = (double)i + j;
            B[i][j] = (double)i * 0.5 + (j * j);
        }
    }
}

int main() {
    omp_init_lock(&cout_lock); // Ініціалізація замка (Лаб №3)
    int N, choice;
    cout << "Vybrit metod vvedennya:\n1 - Avto, 2 - Z fajlu, 3 - Funkciya: ";
    cin >> choice;

    if (choice == 2) {
        ifstream file("input.txt");
        double temp; int count = 0;
        while (file >> temp) count++;
        file.close();
        if (count == 0) { cout << "Fail porozhniy!" << endl; return 1; }
        N = sqrt(count / 2);
    }
    else {
        cout << "Vvedit N: "; cin >> N;
    }

    vector<vector<double>> A(N, vector<double>(N)), B(N, vector<double>(N)), C(N, vector<double>(N, 0.0));

    if (choice == 1) { generateMatrixAuto(A, N); generateMatrixAuto(B, N); }
    else if (choice == 2) { readFromFile(A, B, N, "input.txt"); }
    else { fillByFunction(A, B, N); }

    // ЛАБ №1: Вступ до потоків
#pragma omp parallel
    {
#pragma omp single
        printf("Dostupno procesoriv: %d\n", omp_get_num_procs());

        // Використання замка для впорядкованого виводу (Лаб №3)
        omp_set_lock(&cout_lock);
        printf("I am %d thread from %d threads!\n", omp_get_thread_num(), omp_get_num_threads());
        omp_unset_lock(&cout_lock);
    }

    // ЛАБ №4: Секції (незалежні блоки коду)
#pragma omp parallel
    {
#pragma omp sections
        {
#pragma omp section
            { printf("Sekciya 1 (Potik %d): Analiz matrici A\n", omp_get_thread_num()); }
#pragma omp section
            { printf("Sekciya 2 (Potik %d): Analiz matrici B\n", omp_get_thread_num()); }
        }
    }

    // 1. Послідовне множення
    double start_seq = omp_get_wtime();
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            for (int k = 0; k < N; k++) C[i][j] += A[i][k] * B[k][j];
    double time_seq = omp_get_wtime() - start_seq;

    printf("\nPoslidovne mnozhennya | Chas: %.4f s\n\n", time_seq);

    // ЛАБ №2: Директива for та опція schedule
    ofstream outFile("proekt_results.txt");
    outFile << "=== ZVIT PROGRAMY (LABS 1-4) ===\n";
    printMatrixToFile(outFile, A, N, "A");
    printMatrixToFile(outFile, B, N, "B");

    vector<int> thread_counts = { 2, 4, 8 };
    for (int threads : thread_counts) {
        omp_set_num_threads(threads);
        double start_par = omp_get_wtime();

        // Використання schedule(static) для розподілу ітерацій (Лаб №2)
#pragma omp parallel for schedule(static) collapse(2)
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                double sum = 0;
                for (int k = 0; k < N; k++) sum += A[i][k] * B[k][j];
                C[i][j] = sum;

                // Вивід номера ітерації (лише для малих N, Вимога Лаб №2)
                if (N <= 4) {
#pragma omp critical // Синхронізація виводу (Лаб №3)
                    printf("[%d]: calculation of the iteration row %d, col %d\n", omp_get_thread_num(), i, j);
                }
            }
        }

        double time_par = omp_get_wtime() - start_par;
        double speedup = time_seq / time_par;
        printf("Parallelnyh (%d) | Chas: %.4f s | S: %.2f\n", threads, time_par, speedup);
        outFile << "Potoky: " << threads << " | Chas: " << time_par << "s | S: " << speedup << "\n";
    }

    printMatrixToFile(outFile, C, N, "C (Result)");
    outFile.close();
    omp_destroy_lock(&cout_lock); // Звільнення замка
    return 0;
}