        // Alternative providers for geometry and motion checks, in metres.
        const std::string shape=std::getenv("TEST_CURVE") ? std::getenv("TEST_CURVE") : "";
        if (shape=="horizontal" || shape=="reverse" || shape=="vertical" || shape=="rotating")
          {
            const double angle = shape=="rotating" ? .2*time : 0.;
            for (auto &point : vertices)
              {
                const double s=(point[1]-.197)/c;
                point=shape=="vertical" ? Point<2>(1.,.1+s) :
                      Point<2>(.6+s*std::cos(angle),.5+s*std::sin(angle));
              }
          }
        if (shape=="reverse")
          {
            std::swap(vertices[1],vertices[2]);
            vertices[2][1]+=1.e-15; // near-collinear backtrack, not an exact overlap
          }
        if (shape=="bend" || (shape=="late" && time>.0249) || (shape=="endpoint" && time>.0299))
          vertices[2][0]+=.01;
        if (shape=="changed" && time>.0249)
          vertices.pop_back();
        if (shape=="outside")
          for (auto &point : vertices)
            point[0]+=1.;
